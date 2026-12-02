import math

from passcritic.calibration import OverrideRecord, b2_monotone, calibrate, conformal_threshold, harm_scores


def test_quantile_index():
    scores = [float(i) for i in range(1, 20)]  # n = 19, alpha = 0.1 -> index 18
    assert conformal_threshold(scores, 0.10) == 18.0
    assert math.isinf(conformal_threshold([1.0, 2.0], 0.10))  # index exceeds n: never override


def test_harm_scores_take_largest_harmful_margin():
    recs = [OverrideRecord("e1", 0.0, False), OverrideRecord("e1", 0.3, True), OverrideRecord("e1", 0.9, False),
            OverrideRecord("e2", 0.0, False)]
    assert harm_scores(recs) == {"e1": 0.3, "e2": 0.0}
    th = calibrate(recs * 1, alpha=0.5)
    assert th.n == 2


def test_b2_monotone():
    assert b2_monotone({"e": [(0.0, True), (0.5, False), (1.0, False)]})
    assert not b2_monotone({"e": [(0.0, False), (0.5, True)]})
