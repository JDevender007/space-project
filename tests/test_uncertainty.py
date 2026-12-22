"""Tests for src/uncertainty.py (BUILD_PROMPT Step 7).

The headline test is the spec's: 10,000 synthetic Gaussian residuals,
alpha=0.1, SplitConformal coverage on FRESH data must land in
[0.88, 0.92], and every interval must satisfy lo <= hi.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FLOOR
from src.data import build_events, make_synthetic_cdms
from src.features import build_feature_table
from src.uncertainty import (
    NormalizedConformal,
    QuantileBand,
    SplitConformal,
    difficulty_scale,
)


@pytest.fixture(scope="module")
def synth() -> tuple[pd.DataFrame, np.ndarray]:
    events = build_events(make_synthetic_cdms(n_events=200, seed=42))
    X, y, _ = build_feature_table(events)
    return X, y


# ---------------------------------------------------------------------------
# SplitConformal
# ---------------------------------------------------------------------------


def test_split_conformal_gaussian_coverage():
    """Spec test: 10,000 N(0,1) residuals, alpha=0.1 -> fresh coverage
    must be between 0.88 and 0.92."""
    rng = np.random.default_rng(42)
    train = rng.normal(0.0, 1.0, 10_000)
    fresh = rng.normal(0.0, 1.0, 10_000)

    conf = SplitConformal(alpha=0.10).fit(train)
    lo, hi = conf.interval(np.zeros_like(fresh))
    coverage = float(np.mean((fresh >= lo) & (fresh <= hi)))
    assert 0.88 <= coverage <= 0.92, f"coverage {coverage:.4f} outside band"


def test_split_conformal_level_capped_for_small_samples():
    # n=5, alpha=0.1 -> level = ceil(6*0.9)/5 = 1.2 -> capped at 1.0
    # -> q = max|r| = 5 (conservative fallback)
    conf = SplitConformal(alpha=0.10).fit([1.0, -2.0, 3.0, -4.0, 5.0])
    assert conf.q_ == pytest.approx(5.0)
    lo, hi = conf.interval([0.0, 10.0])
    assert lo.tolist() == pytest.approx([-5.0, 5.0])
    assert hi.tolist() == pytest.approx([5.0, 15.0])


def test_split_conformal_rejects_bad_input():
    with pytest.raises(RuntimeError):
        SplitConformal().interval([0.0])
    with pytest.raises(ValueError):
        SplitConformal(alpha=0.0).fit([1.0, 2.0])
    with pytest.raises(ValueError):
        SplitConformal().fit([])


# ---------------------------------------------------------------------------
# NormalizedConformal
# ---------------------------------------------------------------------------


def test_normalized_conformal_hand_worked():
    # residuals [-0.2, 0.4], scale [1.0, 2.0], alpha=0.1, n=2 -> level
    # capped at 1.0 -> q = max(|r|/s) = max(0.2, 0.2) = 0.2
    # interval = point +/- q*s -> widths 0.4 and 0.8 (doubling with s)
    conf = NormalizedConformal(alpha=0.10).fit([-0.2, 0.4], [1.0, 2.0])
    assert conf.q_ == pytest.approx(0.2)
    lo, hi = conf.interval([0.0, 0.0], [1.0, 2.0])
    assert lo.tolist() == pytest.approx([-0.2, -0.4])
    assert hi.tolist() == pytest.approx([0.2, 0.4])
    assert np.all(lo <= hi)


def test_normalized_conformal_validates_scale():
    conf = NormalizedConformal()
    with pytest.raises(ValueError):
        conf.fit([1.0], [1.0, 2.0])  # length mismatch
    with pytest.raises(ValueError):
        conf.fit([1.0], [0.0])  # non-positive scale
    with pytest.raises(RuntimeError):
        conf.interval([0.0], [1.0])  # not fitted


# ---------------------------------------------------------------------------
# QuantileBand
# ---------------------------------------------------------------------------


def test_quantile_band_sorted_and_shaped(synth):
    X, y = synth
    band = QuantileBand().fit(X, y)
    lo, hi = band.interval(X)
    assert lo.shape == hi.shape == (len(X),)
    assert np.all(lo <= hi), "band must be sorted lo <= hi"
    assert not np.isnan(lo).any() and not np.isnan(hi).any()
    assert np.all(np.maximum(y, FLOOR) >= FLOOR)  # eval scale sanity


def test_quantile_band_rejects_bad_quantiles():
    with pytest.raises(ValueError):
        QuantileBand(low=0.95, high=0.05)
    with pytest.raises(RuntimeError):
        QuantileBand().interval(pd.DataFrame({"a": [1.0]}))


# ---------------------------------------------------------------------------
# difficulty_scale
# ---------------------------------------------------------------------------


def test_difficulty_scale_formula():
    X = pd.DataFrame(
        {"risk_last_jump": [1.0, -2.0, np.nan], "risk_std": [0.5, np.nan, 3.0]}
    )
    s = difficulty_scale(X)
    # s = 0.1 + |jump| + std, NaN treated as 0
    assert s[0] == pytest.approx(1.6)   # 0.1 + 1.0 + 0.5
    assert s[1] == pytest.approx(2.1)   # 0.1 + 2.0 + 0.0
    assert s[2] == pytest.approx(3.1)   # 0.1 + 0.0 + 3.0
    assert np.all(s > 0)


def test_intervals_always_lo_le_hi(synth):
    """Spec: intervals always satisfy lo <= hi (all three methods)."""
    X, y = synth
    point = np.maximum(y, FLOOR)

    lo, hi = SplitConformal().fit(y - point).interval(point)
    assert np.all(lo <= hi)

    s = difficulty_scale(X)
    lo, hi = NormalizedConformal().fit(y - point, s).interval(point, s)
    assert np.all(lo <= hi)

    lo, hi = QuantileBand().fit(X, y).interval(X)
    assert np.all(lo <= hi)
