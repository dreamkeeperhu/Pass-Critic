"""The 416-D candidate representation x_k (Sec. 3.2, Table S5).

Five blocks, in this order:
  progress-graph state            40  (fixed encoding of the DAG state)
  task instruction                64  (CLIP text embedding, linearly projected)
  candidate-conditioned image    128  (CLIP patch tokens pooled by a candidate/frontier query)
  action chunk + set context     160  (chunk statistics and differences to the other candidates)
  memory alignment                24  (supplied by Dual Memory, zero when memory is off)
Every feature is computable before the chunk is executed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from .dag import MAX_STAGES, TaskDAG
from .progress import CLIP_DIM, CLIP_TOKEN_DIM, ProgressState

GRAPH_DIM, TASK_DIM, IMAGE_DIM, ACTION_DIM, MEMORY_DIM = 40, 64, 128, 160, 24
FEATURE_DIM = GRAPH_DIM + TASK_DIM + IMAGE_DIM + ACTION_DIM + MEMORY_DIM  # 416
MAX_ACTION_DIM = 32
MAX_VIEWS = 4
NUM_PATCHES = 49
ACTION_RAW_DIM = 4 * MAX_ACTION_DIM + 6 + MAX_ACTION_DIM + 4  # 170


# ---------------------------------------------------------------- graph state
def graph_state_vector(dag: TaskDAG, state: ProgressState, *, recovery_round: int = 0,
                       max_rounds: int = 2, decision_fraction: float = 0.0) -> np.ndarray:
    """40-D encoding: completed, frontier, stage probabilities, depth of the active stage, and 8 scalars."""

    v = np.zeros(GRAPH_DIM, dtype=np.float32)
    n = len(dag.stages)
    for i, sid in enumerate(dag.ids):
        v[i] = sid in state.completed
        v[MAX_STAGES + i] = sid in state.frontier
        v[2 * MAX_STAGES + i] = state.stage_probs.get(sid, 0.0)
    if state.stage is not None:
        v[3 * MAX_STAGES + min(dag.depth(state.stage), MAX_STAGES - 1)] = 1.0
    v[32:40] = (
        len(state.completed) / n,
        n / MAX_STAGES,
        len(state.frontier) / n,
        float(state.done),
        recovery_round / max(1, max_rounds),
        float(decision_fraction),
        float(len(state.frontier) > 1),  # parallel branches open
        1.0,  # bias
    )
    return v


# ------------------------------------------------------------- action stats
@dataclass
class ActionNormalizer:
    """Per-channel normalization of policy outputs (fit on training candidates)."""

    mean: np.ndarray
    std: np.ndarray
    gripper_channels: tuple[int, ...] = ()

    @classmethod
    def fit(cls, chunks: np.ndarray, gripper_channels: tuple[int, ...] = ()) -> "ActionNormalizer":
        flat = chunks.reshape(-1, chunks.shape[-1])
        return cls(flat.mean(0), flat.std(0) + 1e-6, tuple(gripper_channels))

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "gripper_channels": list(self.gripper_channels)}

    @classmethod
    def from_dict(cls, d: dict) -> "ActionNormalizer":
        return cls(np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32), tuple(d["gripper_channels"]))


def action_raw_features(actions: np.ndarray, norm: ActionNormalizer) -> np.ndarray:
    """[K, H, d_a] candidate chunks -> [K, 170] statistics before projection.

    Per channel: mean, min, max, and endpoint change of the normalized chunk.
    Gripper: mean, min, max, start, end, and number of open/close switches.
    Set context: normalized difference of the channel means from the other
    candidates, plus distances to the anchor and to the other candidates.
    """

    k, _, d = actions.shape
    a = (actions - norm.mean) / norm.std
    stats = np.zeros((k, 4, MAX_ACTION_DIM), np.float32)
    stats[:, 0, :d] = a.mean(1)
    stats[:, 1, :d] = a.min(1)
    stats[:, 2, :d] = a.max(1)
    stats[:, 3, :d] = a[:, -1] - a[:, 0]

    grip = np.zeros((k, 6), np.float32)
    if norm.gripper_channels:
        g = actions[:, :, list(norm.gripper_channels)]  # raw gripper command
        binary = g > np.median(g)
        grip[:] = np.stack([g.mean((1, 2)), g.min((1, 2)), g.max((1, 2)), g[:, 0].mean(1), g[:, -1].mean(1),
                            (np.diff(binary, axis=1) != 0).sum((1, 2))], axis=1)

    means = a.mean(1)  # [K, d]
    ctx = np.zeros((k, MAX_ACTION_DIM), np.float32)
    dist = np.zeros((k, 4), np.float32)
    flat = a.reshape(k, -1)
    pair = np.linalg.norm(flat[:, None] - flat[None], axis=-1) / np.sqrt(flat.shape[1])
    spread = pair.sum(1) / max(1, k - 1)  # mean distance of each candidate to the rest
    for i in range(k):
        others = [j for j in range(k) if j != i]
        if others:
            ref = means[others]
            ctx[i, :d] = (means[i] - ref.mean(0)) / (ref.std(0) + 1.0)
            # distance to anchor, mean/min distance to the others, and centrality in the set
            dist[i] = (pair[i, 0], spread[i], pair[i, others].min(), (spread[others] > spread[i]).mean())
    return np.concatenate([stats.reshape(k, -1), grip, ctx, dist], axis=1)


# ------------------------------------------------------------------ inputs
@dataclass
class DecisionInputs:
    """Everything the critic sees at one decision (one candidate set)."""

    action_raw: Tensor  # [K, 170]
    graph: Tensor  # [40]
    task_emb: Tensor  # [512]
    stage_emb: Tensor  # [512] text embedding of the active frontier stage
    view_tokens: Tensor  # [V, 49, 768]
    memory: Tensor  # [K, 24]

    def to(self, device) -> "DecisionInputs":
        return DecisionInputs(*(getattr(self, f).to(device) for f in self.__dataclass_fields__))


class CandidateEncoder(nn.Module):
    """Learned projections that turn DecisionInputs into x_k in R^416."""

    def __init__(self, heads: int = 4):
        super().__init__()
        self.action_proj = nn.Sequential(nn.Linear(ACTION_RAW_DIM, ACTION_DIM), nn.LayerNorm(ACTION_DIM))
        self.task_proj = nn.Linear(CLIP_DIM, TASK_DIM)
        self.token_proj = nn.Linear(CLIP_TOKEN_DIM, IMAGE_DIM)
        self.view_emb = nn.Parameter(torch.zeros(MAX_VIEWS, 1, IMAGE_DIM))
        self.pos_emb = nn.Parameter(torch.zeros(1, NUM_PATCHES, IMAGE_DIM))
        self.query = nn.Linear(ACTION_DIM + CLIP_DIM, IMAGE_DIM)
        self.attn = nn.MultiheadAttention(IMAGE_DIM, heads, batch_first=True)
        nn.init.normal_(self.view_emb, std=0.02)
        nn.init.normal_(self.pos_emb, std=0.02)

    def forward(self, x: DecisionInputs) -> Tensor:
        k = x.action_raw.shape[0]
        q_action = self.action_proj(x.action_raw)  # [K, 160]
        v = x.view_tokens.shape[0]
        tokens = self.token_proj(x.view_tokens) + self.view_emb[:v] + self.pos_emb  # [V, 49, 128]
        tokens = tokens.reshape(1, -1, IMAGE_DIM).expand(k, -1, -1)
        query = self.query(torch.cat([q_action, x.stage_emb.expand(k, -1)], dim=-1)).unsqueeze(1)
        q_image, _ = self.attn(query, tokens, tokens, need_weights=False)
        task = self.task_proj(_l2(x.task_emb)).expand(k, -1)
        return torch.cat([x.graph.expand(k, -1), task, q_image.squeeze(1), q_action, x.memory], dim=-1)


def _l2(x: Tensor) -> Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
