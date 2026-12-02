"""Phase-semantic verdicts (Eq. 2 of the paper).

A candidate is first located relative to the current frontier (past, frontier,
future). Past and future candidates are Redundant and Premature. Frontier
candidates are split by feasibility into Progressing and Infeasible.
"""

from __future__ import annotations

from enum import Enum, IntEnum
from typing import NamedTuple

import torch
from torch import Tensor


class Phase(IntEnum):
    PAST = 0
    FRONTIER = 1
    FUTURE = 2


class Verdict(str, Enum):
    PROGRESSING = "progressing"
    PREMATURE = "premature"
    REDUNDANT = "redundant"
    INFEASIBLE = "infeasible"


# Column order of every four-way probability tensor in this code base.
VERDICTS: tuple[Verdict, ...] = (
    Verdict.PROGRESSING,
    Verdict.PREMATURE,
    Verdict.REDUNDANT,
    Verdict.INFEASIBLE,
)
VERDICT_INDEX = {verdict: index for index, verdict in enumerate(VERDICTS)}

# Failure verdicts that can route a recovery, in the conservative tie order
# Infeasible > Premature > Redundant (Appendix D).
FAILURE_TIE_ORDER: tuple[Verdict, ...] = (
    Verdict.INFEASIBLE,
    Verdict.PREMATURE,
    Verdict.REDUNDANT,
)


def compose_verdict(phase: Phase | int, feasible: bool) -> Verdict:
    """Exhaustive priority rule: phase relation first, then feasibility."""

    phase = Phase(int(phase))
    if phase is Phase.PAST:
        return Verdict.REDUNDANT
    if phase is Phase.FUTURE:
        return Verdict.PREMATURE
    return Verdict.PROGRESSING if feasible else Verdict.INFEASIBLE


class VerdictPosterior(NamedTuple):
    phase: Tensor  # [..., 3] past / frontier / future
    feasibility: Tensor  # [...]  p(feasible)
    verdict: Tensor  # [..., 4] in VERDICTS order
    p_progress: Tensor  # [...]  p(Progressing) = p(frontier) * p(feasible)
    hard: list  # decoded Verdict per candidate (flattened leading shape)


def verdict_posterior(phase_logits: Tensor, feasibility_logit: Tensor) -> VerdictPosterior:
    """Compose the four-way distribution from the phase and feasibility heads."""

    phase = torch.softmax(phase_logits, dim=-1)
    feas = torch.sigmoid(feasibility_logit)
    past, frontier, future = phase.unbind(dim=-1)
    p_progress = frontier * feas
    verdict = torch.stack((p_progress, future, past, frontier * (1.0 - feas)), dim=-1)
    # Hard verdict follows the deterministic rule on the argmax phase.
    phase_id = phase.argmax(dim=-1).reshape(-1).tolist()
    feasible = (feas >= 0.5).reshape(-1).tolist()
    hard = [compose_verdict(p, f) for p, f in zip(phase_id, feasible)]
    return VerdictPosterior(phase, feas, verdict, p_progress, hard)


def set_level_failure_verdict(verdict_probs: Tensor) -> Verdict:
    """Dominant failure verdict aggregated over a candidate set ([K, 4])."""

    mass = verdict_probs.sum(dim=0)
    best = None
    for verdict in FAILURE_TIE_ORDER:  # earlier entries win ties
        value = float(mass[VERDICT_INDEX[verdict]])
        if best is None or value > best[1] + 1e-12:
            best = (verdict, value)
    return best[0]
