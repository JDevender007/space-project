"""Tests for src/metrics.py and src/baselines.py (BUILD_PROMPT Step 5).

Every expected number is worked by hand in the comments -- AGENTS.md
rule 1: no invented numbers.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.baselines import (
    constant_prediction,
    latest_risk_prediction,
    mean_history_prediction,
)
from src.config import CLIP_LOW, HIGH_RISK
from src.metrics import challenge_score, f_beta, interval_coverage

# the spec's hand-worked example:
#   r_true = [-5.0, -4.0, -20.0, -7.0]
#   r_pred = [-5.5, -6.001, -6.001, -5.0]
# true HR  (>= -6): events 0, 1        -> n_true_hr = 2
# pred HR  (>= -6): events 0, 3
# TP = {0} = 1, FP = {3} = 1, FN = {1} = 1
# P = R = 0.5, F2 = (1+4)*0.5*0.5 / (4*0.5 + 0.5) = 1.25 / 2.5 = 0.5
# MSE_HR over true-HR events 0, 1:
#   event 0: (-5.0 - (-5.5))^2   = 0.5^2   = 0.25
#   event 1: (-4.0 - (-6.001))^2 = 2.001^2 = 4.004001
#   MSE_HR = (0.25 + 4.004001) / 2 = 2.1270005
# score = 2.1270005 / 0.5 = 4.254001
R_TRUE = [-5.0, -4.0, -20.0, -7.0]
R_PRED = [-5.5, -6.001, -6.001, -5.0]

MSE_HR_EXPECTED = (0.5**2 + 2.001**2) / 2.0  # 2.1270005
F2_EXPECTED = 0.5
SCORE_EXPECTED = MSE_HR_EXPECTED / F2_EXPECTED  # 4.254001


# ---------------------------------------------------------------------------
# f_beta
# ---------------------------------------------------------------------------


def test_f_beta_hand_worked():
    true_hr = np.array([True, True, False, False])
    pred_hr = np.array([True, False, False, True])
    assert f_beta(true_hr, pred_hr, beta=2.0) == pytest.approx(
        F2_EXPECTED, abs=1e-9
    )


def test_f_beta_zero_when_no_tp():
    assert f_beta([True, False], [False, False]) == 0.0
    assert f_beta([], []) == 0.0


def test_f_beta_perfect():
    assert f_beta([True, False], [True, False]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# challenge_score -- the spec's worked example, asserted to 1e-9
# ---------------------------------------------------------------------------


def test_challenge_score_hand_worked():
    out = challenge_score(R_TRUE, R_PRED)
    assert out["mse_hr"] == pytest.approx(MSE_HR_EXPECTED, abs=1e-9)
    assert out["f2"] == pytest.approx(F2_EXPECTED, abs=1e-9)
    assert out["score"] == pytest.approx(SCORE_EXPECTED, abs=1e-9)
    assert out["recall_hr"] == pytest.approx(0.5, abs=1e-9)
    assert out["precision_hr"] == pytest.approx(0.5, abs=1e-9)
    assert out["n_true_hr"] == 2
    assert set(out) == {
        "score",
        "mse_hr",
        "f2",
        "recall_hr",
        "precision_hr",
        "n_true_hr",
    }


def test_challenge_score_perfect_predictions_give_zero_mse():
    out = challenge_score(R_TRUE, R_TRUE)
    assert out["mse_hr"] == 0.0
    assert out["f2"] == pytest.approx(1.0, abs=1e-9)
    assert out["score"] == 0.0


def test_challenge_score_no_predicted_high_risk_is_inf():
    pred = [CLIP_LOW] * len(R_TRUE)  # nothing >= -6
    out = challenge_score(R_TRUE, pred)
    assert out["f2"] == 0.0
    assert math.isinf(out["score"])
    assert out["recall_hr"] == 0.0
    assert out["precision_hr"] == 0.0
    assert out["n_true_hr"] == 2
    # MSE_HR still computable over the 2 true-HR events
    expected = ((-5.0 - CLIP_LOW) ** 2 + (-4.0 - CLIP_LOW) ** 2) / 2.0
    assert out["mse_hr"] == pytest.approx(expected, abs=1e-9)


def test_challenge_score_uses_only_true_high_risk_events_for_mse():
    # event 2 is true-low (-20) but predicted way off (-6.001 vs -20);
    # it must NOT enter MSE_HR (only events 0 and 1 are true HR)
    out = challenge_score(R_TRUE, R_PRED)
    errors_from_low_events = (-20.0 - (-6.001)) ** 2
    assert out["mse_hr"] < errors_from_low_events  # excluded by design
    assert out["n_true_hr"] == 2


def test_challenge_score_threshold_is_inclusive():
    # exactly -6.0 counts as high risk on both sides
    out = challenge_score([-6.0], [-6.0])
    assert out["n_true_hr"] == 1
    assert out["f2"] == pytest.approx(1.0)
    assert out["mse_hr"] == 0.0
    assert out["score"] == 0.0


def test_challenge_score_clips_predictions_below_minus_six():
    # official rule (AGENTS.md section 5): a prediction below -6 is
    # scored as -6.001, so -10.0 must not enter MSE_HR as -10.0
    out = challenge_score([-5.0], [-10.0])
    assert out["mse_hr"] == pytest.approx((-5.0 - CLIP_LOW) ** 2)
    # the high-risk call is unchanged by the clip (both are below -6)
    assert out["f2"] == 0.0
    # already-canonical values are idempotent under the rule
    again = challenge_score([-5.0], [CLIP_LOW])
    assert again["mse_hr"] == pytest.approx(out["mse_hr"])


def test_challenge_score_rejects_length_mismatch():
    with pytest.raises(ValueError):
        challenge_score([1.0, 2.0], [1.0])


# ---------------------------------------------------------------------------
# interval_coverage
# ---------------------------------------------------------------------------


def test_interval_coverage_hand_worked():
    # y    = [1.0, 2.0, 3.0]
    # lo   = [0.0, 2.5, 1.0]
    # hi   = [1.5, 3.0, 2.0]
    # inside: yes, no, no  -> coverage = 1/3
    # widths: 1.5, 0.5, 1.0 -> mean = 1.0
    out = interval_coverage([1.0, 2.0, 3.0], [0.0, 2.5, 1.0], [1.5, 3.0, 2.0])
    assert out["coverage"] == pytest.approx(1.0 / 3.0, abs=1e-9)
    assert out["mean_width"] == pytest.approx(1.0, abs=1e-9)


def test_interval_coverage_empty_and_mismatch():
    assert interval_coverage([], [], []) == {"coverage": 0.0, "mean_width": 0.0}
    with pytest.raises(ValueError):
        interval_coverage([1.0], [0.0], [1.0, 2.0])


# ---------------------------------------------------------------------------
# baselines -- hand-made feature frame
# ---------------------------------------------------------------------------


@pytest.fixture
def X() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "last_risk": [-5.0, -7.0, -6.0],
            "risk_mean": [-4.0, -20.0, -6.5],
        }
    )


def test_latest_risk_prediction(X):
    # -5.0 >= -6 keeps -5.0 ; -7.0 < -6 -> -6.001 ; -6.0 >= -6 keeps -6.0
    pred = latest_risk_prediction(X)
    assert pred.tolist() == [-5.0, CLIP_LOW, -6.0]


def test_constant_prediction(X):
    pred = constant_prediction(X)
    assert pred.tolist() == [CLIP_LOW] * 3


def test_mean_history_prediction(X):
    # -4.0 keeps ; -20.0 -> -6.001 ; -6.5 -> -6.001
    pred = mean_history_prediction(X)
    assert pred.tolist() == [-4.0, CLIP_LOW, CLIP_LOW]


def test_baselines_feed_challenge_score():
    y = np.array(R_TRUE)
    X = pd.DataFrame(
        {"last_risk": [-5.0, -4.0, -20.0, -7.0], "risk_mean": R_PRED}
    )
    # LRP clips to [-5.0, -4.0, -6.001, -6.001] -> calls HR on events 0,1,
    # exactly the true HR set -> F2 = 1, both true-HR errors 0 -> score 0
    out = challenge_score(y, latest_risk_prediction(X))
    assert out["score"] == 0.0
    assert out["f2"] == pytest.approx(1.0, abs=1e-9)
    # risk_mean is already in canonical form, so the mean-history baseline
    # reproduces the spec's worked r_pred exactly -> the worked score
    out_mean = challenge_score(y, mean_history_prediction(X))
    assert out_mean["score"] == pytest.approx(SCORE_EXPECTED, abs=1e-9)
    # constant baseline never calls high risk -> inf
    assert math.isinf(challenge_score(y, constant_prediction(X))["score"])
