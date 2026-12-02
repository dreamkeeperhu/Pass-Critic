"""Semantic admission, calibrated acceptance, and bounded recovery (Eq. 4).

D(A, b) = a^(k*)                         if F != {} and s_k* - s_0 > tau
        = D({a^(0)} U C(v_hat), b + 1)   if F == {} and b < B
        = a^(0)                          otherwise
with F = {k > 0 : verdict_k = Progressing, p_prog_k >= p_min, risk_k <= r_max}.
This module evaluates one level of the recursion; the controller redraws
C(v_hat) and calls it again.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .calibration import Thresholds
from .critic import CriticOutput
from .semantics import Verdict, set_level_failure_verdict


@dataclass
class Decision:
    kind: str  # "accept" | "anchor" | "recover"
    index: int  # executed candidate (0 = anchor); -1 when recovering
    admitted: list[int] = field(default_factory=list)
    margin: float | None = None
    recovery_verdict: Verdict | None = None
    verdicts: list[Verdict] = field(default_factory=list)


def admitted_set(out: CriticOutput, th: Thresholds) -> list[int]:
    post = out.posterior
    risk = out.risk
    return [k for k in range(1, len(post.hard))
            if post.hard[k] is Verdict.PROGRESSING
            and float(post.p_progress[k]) >= th.p_min
            and float(risk[k]) <= th.r_max]


def decide(out: CriticOutput, th: Thresholds, *, recovery_round: int, max_rounds: int = 2,
           early_recovery: bool = False) -> Decision:
    """One step of the decision operator.

    ``early_recovery`` is the generation-bias signal of Dual Memory: at stages
    with recorded failures, an anchor judged non-Progressing is not kept when
    the best challenger misses the margin, and a recovery round is used instead.
    """

    post = out.posterior
    admitted = admitted_set(out, th)
    can_recover = recovery_round < max_rounds
    if admitted:
        best = max(admitted, key=lambda k: float(out.rank[k]))
        margin = float(out.rank[best] - out.rank[0])
        if margin > th.tau:
            return Decision("accept", best, admitted, margin, verdicts=post.hard)
        if early_recovery and can_recover and post.hard[0] is not Verdict.PROGRESSING:
            return Decision("recover", -1, admitted, margin, set_level_failure_verdict(post.verdict), post.hard)
        return Decision("anchor", 0, admitted, margin, verdicts=post.hard)
    if can_recover:
        return Decision("recover", -1, admitted, None, set_level_failure_verdict(post.verdict), post.hard)
    return Decision("anchor", 0, admitted, None, verdicts=post.hard)
