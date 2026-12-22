"""Tests for src/model.py (BUILD_PROMPT Step 6).

Run on make_synthetic_cdms data only; every assertion is structural
(lengths, canonical scale, OOF guarantee) - no invented numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CLIP_LOW, HIGH_RISK
from src.data import build_events, make_synthetic_cdms
from src.features import build_feature_table
from src.model import W_GRID, HybridRiskModel, LightGBMRiskModel

DETAIL_COLUMNS = ["latest_risk", "point", "p_high_risk", "final"]


@pytest.fixture(scope="module")
def synth() -> tuple[pd.DataFrame, np.ndarray]:
    """One synthetic feature table shared by all tests in this module."""
    events = build_events(make_synthetic_cdms(n_events=200, seed=42))
    X, y, _ = build_feature_table(events)
    return X, y


@pytest.fixture(scope="module")
def fitted(synth) -> tuple[HybridRiskModel, pd.DataFrame, np.ndarray]:
    X, y = synth
    model = HybridRiskModel().fit(X, y)
    return model, X, y


def _assert_canonical(final: np.ndarray) -> None:
    """Every value must be CLIP_LOW or >= HIGH_RISK, never NaN/inf."""
    assert not np.isnan(final).any()
    assert not np.isinf(final).any()
    ok = (final == CLIP_LOW) | (final >= HIGH_RISK)
    assert ok.all(), f"off-scale finals: {final[~ok][:5]}"


# ---------------------------------------------------------------------------
# HybridRiskModel
# ---------------------------------------------------------------------------


def test_fit_predict_runs_with_matching_lengths(fitted):
    model, X, y = fitted
    pred = model.predict(X)
    assert pred.shape == (len(X),)

    details = model.predict_details(X)
    assert list(details.columns) == DETAIL_COLUMNS
    assert len(details) == len(X)
    assert not details["final"].isna().any()
    assert details["p_high_risk"].between(0.0, 1.0).all()


def test_finals_live_on_the_canonical_scale(fitted):
    model, X, _ = fitted
    _assert_canonical(model.predict(X))


def test_oof_score_never_worse_than_lrp(fitted):
    """w=0 + mode 'point' IS the LRP baseline, so tuning cannot regress."""
    model, _, _ = fitted
    assert model.oof_score_ <= model.oof_lrp_score_ + 1e-9


def test_tuned_attributes_are_stored(fitted):
    model, X, y = fitted
    assert model.w_ in W_GRID
    assert model.mode_ in ("point", "clf")
    if model.mode_ == "point":
        assert np.isnan(model.threshold_)
    else:
        assert 0.01 <= model.threshold_ <= 0.95
    assert model.oof_residuals_.shape == (len(X),)
    assert np.isfinite(model.oof_residuals_).all()
    # stored schema = input columns minus the all-NaN ones (dropped so
    # sklearn's HGB binning does not crash on empty columns)
    expected = [c for c in X.columns if not X[c].isna().all()]
    assert model.feature_names_ == expected
    assert np.isfinite(model.oof_score_)
    assert np.isfinite(model.oof_lrp_score_)


def test_save_then_load_gives_identical_predictions(fitted, tmp_path):
    model, X, _ = fitted
    path = model.save(tmp_path / "hybrid.joblib")
    loaded = HybridRiskModel.load(path)
    assert isinstance(loaded, HybridRiskModel)
    assert np.array_equal(loaded.predict(X), model.predict(X))
    assert loaded.w_ == model.w_
    assert loaded.mode_ == model.mode_


def test_predict_before_fit_raises(synth):
    X, _ = synth
    with pytest.raises(RuntimeError):
        HybridRiskModel().predict(X)


def test_fit_rejects_nan_targets(synth):
    X, y = synth
    y_bad = y.copy()
    y_bad[0] = np.nan
    with pytest.raises(ValueError):
        HybridRiskModel().fit(X, y_bad)


def test_fit_rejects_too_few_positives(synth):
    X, y = synth
    y_bad = np.full(len(y), -20.0)  # zero high-risk events
    with pytest.raises(ValueError):
        HybridRiskModel().fit(X, y_bad)


# ---------------------------------------------------------------------------
# LightGBMRiskModel -- same interface
# ---------------------------------------------------------------------------


def test_lightgbm_fit_predict_and_scale(synth):
    X, y = synth
    model = LightGBMRiskModel().fit(X, y)
    pred = model.predict(X)
    assert pred.shape == (len(X),)
    _assert_canonical(pred)
    assert model.oof_score_ <= model.oof_lrp_score_ + 1e-9
    assert model.w_ in W_GRID


def test_lightgbm_save_load_roundtrip(synth, tmp_path):
    X, y = synth
    model = LightGBMRiskModel().fit(X, y)
    path = model.save(tmp_path / "lgbm.joblib")
    loaded = LightGBMRiskModel.load(path)
    assert np.array_equal(loaded.predict(X), model.predict(X))
