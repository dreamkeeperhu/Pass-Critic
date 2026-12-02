import math

import torch

from passcritic.calibration import Thresholds
from passcritic.critic import CriticOutput
from passcritic.decision import decide
from passcritic.semantics import Verdict

BIG = 8.0


def output(phases, feasible, rank, risk=None):
    """phases: 0 past, 1 frontier, 2 future per candidate."""
    k = len(phases)
    logits = torch.full((k, 3), -BIG)
    logits[torch.arange(k), torch.tensor(phases)] = BIG
    feas = torch.tensor([BIG if f else -BIG for f in feasible])
    risk = torch.full((k,), -BIG) if risk is None else torch.tensor(risk)
    return CriticOutput(logits, feas, torch.tensor(rank, dtype=torch.float32), risk)


TH = Thresholds(tau=0.5, p_min=0.5, r_max=0.5)


def test_accepts_admitted_challenger_above_margin():
    out = output([1, 1, 2], [1, 1, 1], [0.0, 1.0, 5.0])
    d = decide(out, TH, recovery_round=0)
    assert d.kind == "accept" and d.index == 1 and d.admitted == [1]


def test_keeps_anchor_below_margin():
    d = decide(output([1, 1], [1, 1], [0.0, 0.2]), TH, recovery_round=0)
    assert d.kind == "anchor" and d.index == 0


def test_recovery_routes_dominant_failure():
    out = output([1, 2, 2, 0], [1, 1, 1, 1], [0.0, 1.0, 1.0, 1.0])
    d = decide(out, TH, recovery_round=0, max_rounds=2)
    assert d.kind == "recover" and d.recovery_verdict is Verdict.PREMATURE
    d = decide(out, TH, recovery_round=2, max_rounds=2)
    assert d.kind == "anchor"


def test_risk_screen_and_infinite_tau():
    out = output([1, 1], [1, 1], [0.0, 9.0], risk=[-BIG, BIG])
    assert decide(out, TH, recovery_round=0, max_rounds=0).kind == "anchor"
    never = Thresholds(tau=math.inf, p_min=0.5, r_max=0.5)
    assert decide(output([1, 1], [1, 1], [0.0, 9.0]), never, recovery_round=0).kind == "anchor"


def test_early_recovery_from_memory():
    out = output([2, 1], [1, 1], [0.0, 0.2])  # anchor is Premature, challenger misses the margin
    assert decide(out, TH, recovery_round=0, early_recovery=True).kind == "recover"
    assert decide(out, TH, recovery_round=0, early_recovery=False).kind == "anchor"
