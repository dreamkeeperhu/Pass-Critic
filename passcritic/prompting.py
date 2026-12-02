"""Progress-conditioned prompt and verdict-specific recovery instructions (App. C.2).

The prompt keeps the policy's standard task instruction and adds a short
progress clause naming the active frontier stage. During a recovery round it
also carries one instruction tied to the dominant failure verdict. Memory text
is never inserted into the prompt.
"""

from __future__ import annotations

from .dag import TaskDAG
from .progress import ProgressState
from .semantics import Verdict


def progress_prompt(dag: TaskDAG, state: ProgressState, recovery: Verdict | None = None) -> str:
    instruction = dag.instruction.strip().rstrip(".")
    if state.done:
        return f"{instruction}."
    active = [dag.stages[dag.index(s)].description for s in state.frontier]
    clause = f" Current step: {' and '.join(active)}."
    if recovery is not None:
        clause += " " + recovery_instruction(dag, state, recovery)
    return f"{instruction}.{clause}"


def recovery_instruction(dag: TaskDAG, state: ProgressState, verdict: Verdict) -> str:
    """Routing of Sec. 3.2: Premature defers, Redundant refreshes, Infeasible re-solicits."""

    active = dag.stages[dag.index(state.stage)].description if state.stage else "the task"
    if verdict is Verdict.PREMATURE:
        return f"Do not skip ahead; first finish: {active}."
    if verdict is Verdict.REDUNDANT:
        done = [dag.stages[dag.index(s)].description for s in state.completed]
        last = done[-1] if done else "the previous step"
        return f"'{last}' is already done; do not repeat it, continue with: {active}."
    if verdict is Verdict.INFEASIBLE:
        return f"The last attempt could not {active}; try a different way to {active}."
    raise ValueError(f"no recovery instruction for {verdict}")
