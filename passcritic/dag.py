"""Task DAGs, the progress frontier (Eq. 1), and two-pass LLM extraction.

Each task is a small DAG whose nodes are stages with a visually checkable
completion predicate and whose edges are prerequisite relations. The DAG is
generated once per task by an LLM from the natural-language instruction alone
(Appendix C.3) and validated against reference graphs before evaluation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

MAX_STAGES = 8  # every benchmark task uses 3--6 stages; 8 leaves headroom
MAX_LLM_NODES = 7


class DagError(ValueError):
    pass


@dataclass(frozen=True)
class Stage:
    id: str
    description: str


@dataclass(frozen=True)
class TaskDAG:
    stages: tuple[Stage, ...]
    edges: tuple[tuple[str, str], ...] = ()
    task: str = ""
    instruction: str = ""
    _index: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        ids = [stage.id for stage in self.stages]
        if not ids or len(set(ids)) != len(ids):
            raise DagError("stage ids must be non-empty and unique")
        if len(ids) > MAX_STAGES:
            raise DagError(f"at most {MAX_STAGES} stages are supported")
        for src, dst in self.edges:
            if src not in ids or dst not in ids or src == dst:
                raise DagError(f"invalid edge {src}->{dst}")
        if not _is_acyclic(ids, self.edges):
            raise DagError("graph contains a cycle")
        self._index.update({sid: i for i, sid in enumerate(ids)})

    # ------------------------------------------------------------------ queries
    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(stage.id for stage in self.stages)

    def index(self, stage_id: str) -> int:
        return self._index[stage_id]

    def parents(self, stage_id: str) -> frozenset[str]:
        return frozenset(src for src, dst in self.edges if dst == stage_id)

    def frontier(self, completed: Iterable[str]) -> tuple[str, ...]:
        """z_t = {v not in S_t : pa(v) subset of S_t} (Eq. 1)."""

        done = set(completed)
        return tuple(v for v in self.ids if v not in done and self.parents(v) <= done)

    def ancestors(self, stage_id: str) -> frozenset[str]:
        out, stack = set(), list(self.parents(stage_id))
        while stack:
            node = stack.pop()
            if node not in out:
                out.add(node)
                stack.extend(self.parents(node))
        return frozenset(out)

    def depth(self, stage_id: str) -> int:
        parents = self.parents(stage_id)
        return 0 if not parents else 1 + max(self.depth(p) for p in parents)

    def topological_order(self) -> tuple[str, ...]:
        return tuple(sorted(self.ids, key=lambda s: (self.depth(s), self.index(s))))

    def relation(self, stage_id: str, completed: Iterable[str]) -> int:
        """Phase of a target stage w.r.t. the frontier: 0 past, 1 frontier, 2 future."""

        done = set(completed)
        if stage_id in done:
            return 0
        return 1 if stage_id in self.frontier(done) else 2

    # ------------------------------------------------------------- (de)serialize
    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "instruction": self.instruction,
            "nodes": [{"id": s.id, "description": s.description} for s in self.stages],
            "edges": [list(e) for e in self.edges],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TaskDAG":
        stages = tuple(Stage(_norm_id(n["id"]), str(n["description"]).strip()) for n in payload["nodes"])
        edges = tuple((_norm_id(a), _norm_id(b)) for a, b in payload.get("edges", []))
        return cls(stages, edges, str(payload.get("task", "")), str(payload.get("instruction", "")))


def load_dags(path: str) -> dict[str, TaskDAG]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {task: TaskDAG.from_dict({**dag, "task": task}) for task, dag in payload.items()}


def save_dags(dags: Mapping[str, TaskDAG], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({task: dag.to_dict() for task, dag in dags.items()}, handle, indent=2)


# ---------------------------------------------------------------------------
# Two-pass LLM extraction (Appendix C.3)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = "You convert robot task instructions into strict JSON task DAGs."

FIRST_PASS = """Convert the robot task instruction below into a task DAG.
Return exactly one JSON object with this schema:
{{"nodes": [{{"id": "snake_case_id", "description": "short action"}}], "edges": [["prerequisite_id", "dependent_id"]]}}
Rules:
- Use 1 to 7 high-level action or verification nodes. Each node must be visually checkable.
- An edge [A, B] means A must finish before B.
- Preserve parallel branches when both are required (for example, two arms acting independently).
- Nodes are robot actions or observable verification events, never bare objects.
- The graph must be acyclic and every edge endpoint must exist.
- Output JSON only, without commentary.

Instruction: {instruction}"""

SECOND_PASS = """Rewrite the draft robot task DAG below as a compact high-level DAG with at most 7 nodes.
Return only one JSON object with nodes [{{"id", "description"}}] and edges [[from, to]].
Requirements:
- Keep every essential physical outcome of the task.
- Merge pose calculations, retries, small motions, and gripper open/close primitives into their parent approach, grasp, place, or lift stage.
- Preserve independent parallel branches and dual-arm dependencies.
- Every edge endpoint must exist, with no self edges or cycles.

Instruction: {instruction}
Draft:
{draft}"""


def parse_dag(text: str, *, max_nodes: int = MAX_LLM_NODES, task: str = "", instruction: str = "") -> TaskDAG:
    payload = _first_json_object(text)
    nodes = payload.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise DagError("nodes must be a non-empty list")
    if len(nodes) > max_nodes:
        raise DagError(f"draft has {len(nodes)} nodes (> {max_nodes})")
    return TaskDAG.from_dict({"nodes": nodes, "edges": payload.get("edges", []), "task": task, "instruction": instruction})


def repair_dag(text: str, *, task: str = "", instruction: str = "") -> TaskDAG:
    """Structural repair of a draft: drop invalid edges, break cycles, cap size."""

    try:
        payload = _first_json_object(text)
        raw_nodes = [n for n in payload.get("nodes", []) if isinstance(n, Mapping)]
    except DagError:
        raw_nodes, payload = [], {}
    stages, seen = [], set()
    for node in raw_nodes:
        sid = _norm_id(node.get("id", ""))
        desc = str(node.get("description", sid)).strip() or sid
        if sid and sid not in seen:
            seen.add(sid)
            stages.append(Stage(sid, desc))
    if not stages:  # last resort: a single stage that is the whole instruction
        stages = [Stage("complete_task", instruction or task or "complete the task")]
    stages = stages[:MAX_LLM_NODES]
    ids = [s.id for s in stages]
    edges: list[tuple[str, str]] = []
    for edge in payload.get("edges", []) if isinstance(payload, Mapping) else []:
        if isinstance(edge, (list, tuple)) and len(edge) == 2:
            src, dst = _norm_id(edge[0]), _norm_id(edge[1])
            if src in ids and dst in ids and src != dst and (src, dst) not in edges:
                if _is_acyclic(ids, tuple(edges) + ((src, dst),)):
                    edges.append((src, dst))
    return TaskDAG(tuple(stages), tuple(edges), task, instruction)


def extract_dag(
    generate: Callable[[str, str], str],
    *,
    task: str,
    instruction: str,
    bimanual: bool = False,
) -> tuple[TaskDAG, dict[str, Any]]:
    """Two-pass protocol.

    ``generate(system_prompt, user_prompt)`` returns the raw LLM text. The second
    (compression) pass runs when the first draft is invalid or oversized, or when
    the task is bimanual. If both passes are invalid, the first draft is repaired.
    """

    trace: dict[str, Any] = {"task": task}
    draft = generate(SYSTEM_PROMPT, FIRST_PASS.format(instruction=instruction))
    trace["first_pass"] = draft
    first: TaskDAG | None = None
    try:
        first = parse_dag(draft, task=task, instruction=instruction)
    except (DagError, KeyError, TypeError, ValueError) as exc:
        trace["first_pass_error"] = str(exc)
    if first is not None and not bimanual:
        trace["source"] = "first_pass"
        return first, trace

    second_text = generate(SYSTEM_PROMPT, SECOND_PASS.format(instruction=instruction, draft=draft))
    trace["second_pass"] = second_text
    try:
        dag = parse_dag(second_text, task=task, instruction=instruction)
        trace["source"] = "second_pass"
        return dag, trace
    except (DagError, KeyError, TypeError, ValueError) as exc:
        trace["second_pass_error"] = str(exc)
    if first is not None:
        trace["source"] = "first_pass"
        return first, trace
    trace["source"] = "repair"
    return repair_dag(draft, task=task, instruction=instruction), trace


class HFGenerator:
    """Greedy decoding with a local Hugging Face chat model (Qwen3-4B-Instruct-2507)."""

    def __init__(self, model: str = "Qwen/Qwen3-4B-Instruct-2507", device: str = "cuda", max_new_tokens: int = 512):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype).to(device).eval()
        self.device, self.max_new_tokens = device, max_new_tokens

    def __call__(self, system: str, user: str) -> str:
        import torch

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Agreement with reference graphs (Table S3)
# ---------------------------------------------------------------------------

_STOP = {"a", "an", "the", "to", "of", "on", "in", "into", "and", "with", "from", "for", "its"}
_ALIAS = {"reach": "approach", "locate": "approach", "grab": "grasp", "contact": "grasp", "place": "put",
          "release": "put", "press": "activate", "push": "activate", "stabilize": "verify", "check": "verify"}


def _tokens(stage: Stage) -> set[str]:
    words = re.findall(r"[a-z0-9]+", f"{stage.id} {stage.description}".lower())
    out = set()
    for word in words:
        word = _ALIAS.get(word, word)
        for suffix in ("ing", "ed", "s"):
            if word.endswith(suffix) and len(word) > len(suffix) + 3:
                word = word[: -len(suffix)]
                break
        word = _ALIAS.get(word, word)
        if word not in _STOP:
            out.add(word)
    return out


def _similarity(a: Stage, b: Stage) -> float:
    if a.id == b.id:
        return 1.0
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    overlap = len(ta & tb)
    return 0.5 * overlap / min(len(ta), len(tb)) + 0.5 * overlap / len(ta | tb)


def dag_agreement(predicted: TaskDAG, reference: TaskDAG, threshold: float = 0.34) -> dict[str, Any]:
    """Stage-set Jaccard and topological-ordering agreement with a reference DAG."""

    pairs = sorted(
        ((_similarity(p, r), p.id, r.id) for p in predicted.stages for r in reference.stages),
        reverse=True,
    )
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for score, pid, rid in pairs:  # greedy one-to-one matching
        if score >= threshold and pid not in mapping and rid not in used:
            mapping[pid] = rid
            used.add(rid)
    matched = len(mapping)
    jaccard = matched / (len(predicted.stages) + len(reference.stages) - matched)
    inverse = {r: p for p, r in mapping.items()}
    ref_ids = reference.ids
    correct = total = 0
    for i, a in enumerate(ref_ids):
        for b in ref_ids[i + 1:]:
            total += 1
            if a in inverse and b in inverse:
                correct += _order(reference, a, b) == _order(predicted, inverse[a], inverse[b])
    ordering = correct / total if total else float(matched == len(ref_ids))
    stage_exact = matched == len(predicted.stages) == len(reference.stages)
    return {
        "stage_set": jaccard,
        "ordering": ordering,
        "exact": bool(stage_exact and correct == total),
        "mapping": mapping,
    }


def _order(dag: TaskDAG, a: str, b: str) -> int:
    if a in dag.ancestors(b):
        return -1
    if b in dag.ancestors(a):
        return 1
    return 0


# ---------------------------------------------------------------------------
def _norm_id(value: Any) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower())).strip("_")


def _first_json_object(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise DagError("no JSON object in model output")


def _is_acyclic(ids: Sequence[str], edges: Sequence[tuple[str, str]]) -> bool:
    indegree = {i: 0 for i in ids}
    children: dict[str, list[str]] = {i: [] for i in ids}
    for src, dst in edges:
        children[src].append(dst)
        indegree[dst] += 1
    ready = [i for i, d in indegree.items() if d == 0]
    seen = 0
    while ready:
        node = ready.pop()
        seen += 1
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    return seen == len(ids)
