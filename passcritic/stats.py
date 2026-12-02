"""Paired statistics used in the paper (Sec. 4.1, App. M).

Paired bootstrap intervals for success-rate differences, exact McNemar tests
for paired binary outcomes, sign-flip tests for CALVIN chain length, and
Wilcoxon signed-rank tests for task-level comparisons.
"""

from __future__ import annotations

from math import comb
from typing import Sequence

import numpy as np


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], *, n_boot: int = 10_000, level: float = 0.95,
                        seed: int = 0, clusters: Sequence[str] | None = None) -> tuple[float, float, float]:
    """Mean of (b - a) in points of percentage and its percentile CI.

    With ``clusters`` (e.g. task names) the bootstrap resamples whole clusters.
    """

    diff = (np.asarray(b, float) - np.asarray(a, float)) * 100.0
    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        boots = diff[idx].mean(1)
    else:
        groups = {}
        for d, c in zip(diff, clusters):
            groups.setdefault(c, []).append(d)
        arrays = [np.asarray(v) for v in groups.values()]
        boots = np.empty(n_boot)
        for i in range(n_boot):
            pick = rng.integers(0, len(arrays), size=len(arrays))
            boots[i] = np.concatenate([arrays[j] for j in pick]).mean()
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(diff.mean()), float(lo), float(hi)


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float]:
    """Two-sided exact McNemar test on paired binary outcomes."""

    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01 = int((~a & b).sum())  # rescued by b
    n10 = int((a & ~b).sum())  # harmed by b
    n = n01 + n10
    if n == 0:
        return {"rescued": 0, "harmed": 0, "p": 1.0}
    k = min(n01, n10)
    p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2**n)
    return {"rescued": n01, "harmed": n10, "p": p}


def sign_flip_test(a: Sequence[float], b: Sequence[float], *, n_perm: int = 100_000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation test on the mean difference."""

    d = np.asarray(b, float) - np.asarray(a, float)
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> float:
    from scipy.stats import wilcoxon

    d = np.asarray(b, float) - np.asarray(a, float)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def interaction_effect(cells: dict[str, Sequence[bool]], *, n_boot: int = 10_000, seed: int = 0) -> dict[str, float]:
    """2x2 interaction (four-way - scalar under gating) - (four-way - scalar ungated) on paired episodes.

    ``cells`` holds per-episode outcomes for keys scalar_ungated, scalar_gated,
    fourway_ungated, fourway_gated.
    """

    x = {k: np.asarray(v, float) for k, v in cells.items()}
    per_ep = (x["fourway_gated"] - x["scalar_gated"]) - (x["fourway_ungated"] - x["scalar_ungated"])
    rng = np.random.default_rng(seed)
    boots = per_ep[rng.integers(0, len(per_ep), size=(n_boot, len(per_ep)))].mean(1) * 100
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p = sign_flip_test(np.zeros_like(per_ep), per_ep, seed=seed)
    return {"interaction_pp": float(per_ep.mean() * 100), "ci_low": float(lo), "ci_high": float(hi), "p": p}
