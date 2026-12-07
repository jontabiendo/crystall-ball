"""Conformal calibration on controlled score streams, without training a model."""

import numpy as np
import pytest

from crystalball.modeling import quantile as Q


def drifting_scores(days=60, per_day=2_000, drift=0.02, seed=0):
    """Nonconformity scores that creep upward each day, like fares moving away from what the
    model learned as the season turns. Returns (scores, day)."""
    rng = np.random.default_rng(seed)
    day = np.repeat(np.arange(days), per_day)
    return rng.normal(size=len(day)) + drift * day, day


def coverage(scores, offsets):
    return float(np.mean(scores <= offsets))


@pytest.mark.parametrize("level", [0.5, 0.8, 0.9])
def test_conformal_quantile_covers_exchangeable_data(level):
    rng = np.random.default_rng(1)
    cal, future = rng.normal(size=5_000), rng.normal(size=50_000)
    assert coverage(future, Q.conformal_quantile(cal, level)) == pytest.approx(level, abs=0.015)


def test_conformal_quantile_rejects_empty():
    with pytest.raises(ValueError):
        Q.conformal_quantile(np.array([]), 0.8)


@pytest.mark.parametrize("level", [0.5, 0.8, 0.9])
def test_aci_holds_coverage_under_drift_where_static_fails(level):
    scores, day = drifting_scores()
    cal, test = day < 20, day >= 20

    static = coverage(scores[test], Q.conformal_quantile(scores[cal], level))
    r = Q.adaptive_offsets(scores, day, level, start=20, window=7, gamma=0.05)
    adaptive = coverage(scores[test], r.row_offsets[test])

    assert static < level - 0.04  # drift breaks the fixed widening...
    assert adaptive == pytest.approx(level, abs=0.015)  # ...and ACI recovers it
    assert len(r.level_path) == 40


def test_aci_only_uses_the_past():
    """Changing a day's scores must not change the offset applied on that same day."""
    scores, day = drifting_scores(days=30, per_day=500)
    before = Q.adaptive_offsets(scores, day, 0.8, start=10).row_offsets
    tampered = scores.copy()
    tampered[day == 15] += 100.0
    after = Q.adaptive_offsets(tampered, day, 0.8, start=10).row_offsets
    np.testing.assert_array_equal(before[day <= 15], after[day <= 15])
    assert not np.array_equal(before[day > 15], after[day > 15])


def test_gamma_zero_is_a_rolling_window():
    scores, day = drifting_scores(days=20, per_day=300)
    r = Q.adaptive_offsets(scores, day, 0.8, start=10, window=5, gamma=0.0)
    for d in range(10, 20):
        expected = Q.conformal_quantile(scores[(day >= d - 5) & (day < d)], 0.8)
        assert np.all(r.row_offsets[day == d] == expected)
    assert r.final_level == 0.8


def test_aci_skips_days_with_no_recent_history():
    scores = np.array([0.0, 1.0, 2.0, 3.0])
    day = np.array([0, 1, 30, 31])
    r = Q.adaptive_offsets(scores, day, 0.5, start=1, window=7)
    assert np.isnan(r.row_offsets[2])  # day 30: nothing in days 23-29
    assert not np.isnan(r.row_offsets[3])
