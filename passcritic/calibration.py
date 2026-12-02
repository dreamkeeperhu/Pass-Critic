"""Harm-score calibration of the acceptance threshold (Algorithm S1, Proposition 1).

For each held-out calibration episode e (memory off), H_e is the largest
challenger margin among overrides that lose an episode the anchor path wins
(H_e = 0 if there is none). The deployed threshold is the
ceil((1 - alpha)(n + 1))-th smallest H_e, or +inf when that index exceeds n.
Overriding only when the margin is strictly greater than the threshold then
bounds the regression probability by alpha on exchangeable targets.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class OverrideRecord:
    """One potential override observed on a calibration episode."""

    episode_id: str
    margin: float  # s_k - s_0 of the challenger that would be executed
    harmful: bool  # the challenger path fails where the anchor path succeeds


@dataclass(frozen=True)
class Thresholds:
    tau: float  # acceptance margin threshold (inf = never override)
    p_min: float  # minimum p(Progressing) for admission
    r_max: float  # maximum predicted recovery risk for admission
    alpha: float = 0.10
    n: int = 0

    def to_json(self) -> str:
        d = asdict(self)
        d["tau"] = None if math.isinf(self.tau) else self.tau
        return json.dumps(d, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Thresholds":
        d = json.loads(text)
        d["tau"] = math.inf if d["tau"] is None else float(d["tau"])
        return cls(**d)


def harm_scores(records: Iterable[OverrideRecord]) -> dict[str, float]:
    """H_e per episode; episodes without harmful overrides get 0."""

    scores: dict[str, float] = defaultdict(float)
    for r in records:
        scores[r.episode_id] = max(scores[r.episode_id], r.margin if r.harmful else 0.0)
    return dict(scores)


def conformal_threshold(scores: Sequence[float], alpha: float = 0.10) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration episodes")
    index = math.ceil((1.0 - alpha) * (n + 1))
    return math.inf if index > n else sorted(scores)[index - 1]


def calibrate(records: Sequence[OverrideRecord], *, alpha: float = 0.10, p_min: float = 0.5,
              r_max: float = 0.5) -> Thresholds:
    """Calibrate tau with (p_min, r_max) fixed beforehand, as in Algorithm S1."""

    scores = harm_scores(records)
    return Thresholds(conformal_threshold(list(scores.values()), alpha), p_min, r_max, alpha, len(scores))


def b2_monotone(regressed_by_threshold: dict[str, list[tuple[float, bool]]]) -> bool:
    """B2 check: raising tau never creates a new regression on any calibration episode."""

    for outcomes in regressed_by_threshold.values():
        seen_clean = False
        for _, regressed in sorted(outcomes):
            if regressed and seen_clean:
                return False
            seen_clean = seen_clean or not regressed
    return True
