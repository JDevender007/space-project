"""Tests for src/decision.py (BUILD_PROMPT Step 8).

The cost-curve test uses a hand-made 6-event example where misses and
false alarms can be counted by hand (see module constants below).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import MONITOR_THRESHOLD, PLAN_THRESHOLD
from src.decision import (
    ACTION_IGNORE,
    ACTION_MONITOR,
    ACTION_PLAN,
    best_threshold,
    cost_curve,
    expected_cost,
    recommend,
)

# ---------------------------------------------------------------------------
# Hand-made 6-event example (counts derived by hand in comments)
# ---------------------------------------------------------------------------
#  event:      0     1     2     3     4     5
Y_TRUE = np.array([-20.0, -20.0, -20.0, -20.0, -5.5, -5.0])  # 4 low, 2 high
UPPER = np.array([-15.0, -12.0, -8.0, -6.5, -6.2, -5.8])
THRESHOLDS = np.array([-10.0, -7.0, -6.0, -5.0])

# t=-10: alerts {2,3,4,5} -> false = low2, low3 = 2; missed = 0
# t=-7 : alerts {3,4,5}   -> false = low3 = 1;      missed = 0
# t=-6 : alerts {5}       -> false = 0;             missed = event4 = 1
# t=-5 : alerts {}        -> false = 0;             missed = 2


# ---------------------------------------------------------------------------
# recommend
# ---------------------------------------------------------------------------


def test_recommend_hand_made_actions():
    #           IGNORE              MONITOR            PLAN        IGNORE
    upper = np.array([-8.0, -6.0, -5.5, -4.0, -3.5, -12.0])
    actions = recommend(upper)
    assert actions.tolist() == [
        ACTION_IGNORE,
        ACTION_MONITOR,          # -6.0 >= -6 inclusive
        ACTION_MONITOR,
        ACTION_PLAN,             # -4.0 >= -4 inclusive
        ACTION_PLAN,
        ACTION_IGNORE,
    ]


def test_recommend_acts_on_upper_bound_only():
    # recommend sees only the upper bound; a low lower bound cannot save it
    assert recommend([-7.0])[0] == ACTION_IGNORE
    assert recommend([-6.9, -5.9])[1] == ACTION_MONITOR  # -5.9 is the upper
    assert recommend([-100.0, -3.9])[1] == ACTION_PLAN


def test_recommend_nan_is_ignore_and_shape_preserved():
    actions = recommend(np.array([[np.nan, -5.0], [-10.0, -3.0]]))
    assert actions.shape == (2, 2)
    assert actions[0, 0] == ACTION_IGNORE
    assert actions[0, 1] == ACTION_MONITOR
    assert actions[1, 0] == ACTION_IGNORE
    assert actions[1, 1] == ACTION_PLAN


def test_recommend_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        recommend([-5.0], plan_thr=-6.0, monitor_thr=-4.0)


def test_recommend_default_thresholds_match_config():
    assert recommend([PLAN_THRESHOLD])[0] == ACTION_PLAN
    assert recommend([MONITOR_THRESHOLD])[0] == ACTION_MONITOR
    assert recommend([MONITOR_THRESHOLD - 0.001])[0] == ACTION_IGNORE


# ---------------------------------------------------------------------------
# cost_curve -- hand-counted 6-event example
# ---------------------------------------------------------------------------


def test_cost_curve_hand_counted():
    curve = cost_curve(Y_TRUE, UPPER, thresholds=THRESHOLDS)
    assert list(curve.columns) == [
        "alert_threshold",
        "missed_high_risk",
        "false_alarms",
        "alerts_per_100_events",
    ]
    assert curve["alert_threshold"].tolist() == THRESHOLDS.tolist()
    assert curve["missed_high_risk"].tolist() == [0, 0, 1, 2]
    assert curve["false_alarms"].tolist() == [2, 1, 0, 0]
    # alerts: 4, 3, 1, 0 of 6 events -> 66.667, 50.0, 16.667, 0.0 per 100
    assert curve["alerts_per_100_events"].tolist() == pytest.approx(
        [100 * 4 / 6, 100 * 3 / 6, 100 * 1 / 6, 0.0]
    )


def test_cost_curve_rejects_length_mismatch():
    with pytest.raises(ValueError):
        cost_curve([1.0, 2.0], [1.0], thresholds=[-6.0])


def test_cost_curve_monotone_misses_and_false_alarms():
    # raising the threshold can only add misses and remove false alarms
    curve = cost_curve(Y_TRUE, UPPER, thresholds=np.arange(-16.0, -4.0, 0.5))
    assert curve["missed_high_risk"].is_monotonic_increasing
    assert curve["false_alarms"].is_monotonic_decreasing


# ---------------------------------------------------------------------------
# expected_cost / best_threshold
# ---------------------------------------------------------------------------


def test_expected_cost_and_best_threshold_hand_worked():
    curve = cost_curve(Y_TRUE, UPPER, thresholds=THRESHOLDS)
    priced = expected_cost(curve, cost_miss=100, cost_false_alarm=1)
    # total = 100*missed + 1*false -> 2, 1, 100, 200
    assert priced["total_cost"].tolist() == [2, 1, 100, 200]

    best = best_threshold(priced)
    assert best["alert_threshold"] == -7.0
    assert best["total_cost"] == 1
    # original curve untouched (expected_cost returns a copy)
    assert "total_cost" not in curve.columns


def test_expected_cost_scales_with_costs():
    curve = cost_curve(Y_TRUE, UPPER, thresholds=THRESHOLDS)
    cheap_miss = expected_cost(curve, cost_miss=0, cost_false_alarm=1)
    # total = false alarms only -> [2, 1, 0, 0]; the first zero row is
    # t=-6, the most aggressive policy that raises no false alarm
    # (it alerts only event 5, a true high-risk event)
    assert best_threshold(cheap_miss)["alert_threshold"] == -6.0


def test_best_threshold_requires_total_cost():
    curve = cost_curve(Y_TRUE, UPPER, thresholds=THRESHOLDS)
    with pytest.raises(ValueError):
        best_threshold(curve)
    with pytest.raises(ValueError):
        best_threshold(curve.iloc[0:0].assign(total_cost=[]))
