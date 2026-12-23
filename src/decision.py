"""Module 6: decision support (BUILD_PROMPT Step 8).

Turns an upper risk bound into an operational recommendation and prices
alert policies:

- :func:`recommend`       -- "PLAN MANOEUVRE" / "MONITOR" / "IGNORE"
  from the UPPER bound of the risk interval (acting on the upper bound
  is conservative: a missed real threat is worse than a false alarm).
- :func:`cost_curve`      -- per alert threshold: missed high-risk
  events, false alarms, alerts per 100 events.
- :func:`expected_cost`   -- adds total_cost = cost_miss * missed +
  cost_false_alarm * false; :func:`best_threshold` picks the minimum.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import HIGH_RISK, MONITOR_THRESHOLD, PLAN_THRESHOLD

#: default alert thresholds for the cost curve
DEFAULT_THRESHOLDS = np.arange(-9.0, -2.5, 0.5)

ACTION_PLAN = "PLAN MANOEUVRE"
ACTION_MONITOR = "MONITOR"
ACTION_IGNORE = "IGNORE"


def recommend(
    upper: np.ndarray,
    plan_thr: float = PLAN_THRESHOLD,
    monitor_thr: float = MONITOR_THRESHOLD,
) -> np.ndarray:
    """Classify each event from its interval UPPER bound.

    Args:
        upper: upper risk bounds (any shape). NaN bounds classify as
            IGNORE (no evidence of risk -> do nothing).
        plan_thr: upper >= this -> "PLAN MANOEUVRE" (default -4).
        monitor_thr: upper >= this -> "MONITOR" (default -6).

    Returns:
        Array of strings with the same shape as ``upper``:
        "PLAN MANOEUVRE" / "MONITOR" / "IGNORE".
    """
    if plan_thr <= monitor_thr:
        raise ValueError(
            f"plan_thr must be above monitor_thr, got {plan_thr} / {monitor_thr}"
        )
    u = np.asarray(upper, dtype=float)
    actions = np.where(
        u >= plan_thr,
        ACTION_PLAN,
        np.where(u >= monitor_thr, ACTION_MONITOR, ACTION_IGNORE),
    )
    return actions


def cost_curve(
    y_true: np.ndarray,
    upper: np.ndarray,
    thresholds: np.ndarray = DEFAULT_THRESHOLDS,
) -> pd.DataFrame:
    """Missed threats and false alarms for every alert threshold.

    An event is ALERTED when ``upper >= threshold``; it is a true threat
    when ``y_true >= HIGH_RISK`` (-6).

    Args:
        y_true: true final risks, one per event.
        upper: upper risk bounds (same length).
        thresholds: alert thresholds to evaluate.

    Returns:
        DataFrame with columns ``alert_threshold``, ``missed_high_risk``,
        ``false_alarms``, ``alerts_per_100_events`` (one row per
        threshold, in the given order).

    Raises:
        ValueError: if lengths differ.
    """
    y = np.asarray(y_true, dtype=float).ravel()
    u = np.asarray(upper, dtype=float).ravel()
    if y.shape != u.shape:
        raise ValueError(
            f"y_true and upper must match, got {y.shape[0]} and {u.shape[0]}"
        )
    is_hr = y >= HIGH_RISK
    n = y.size
    rows = []
    for t in np.asarray(thresholds, dtype=float).ravel():
        alert = u >= t
        rows.append(
            {
                "alert_threshold": float(t),
                "missed_high_risk": int(np.sum(is_hr & ~alert)),
                "false_alarms": int(np.sum(~is_hr & alert)),
                "alerts_per_100_events": (
                    100.0 * int(alert.sum()) / n if n else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)


def expected_cost(
    curve: pd.DataFrame,
    cost_miss: float = 100,
    cost_false_alarm: float = 1,
) -> pd.DataFrame:
    """Add ``total_cost`` to a cost curve.

    total_cost = cost_miss * missed_high_risk + cost_false_alarm * false_alarms.

    Args:
        curve: output of :func:`cost_curve`.
        cost_miss: cost of missing one high-risk event.
        cost_false_alarm: cost of one false alarm.

    Returns:
        A copy of ``curve`` with the ``total_cost`` column added.
    """
    out = curve.copy()
    out["total_cost"] = (
        out["missed_high_risk"] * cost_miss + out["false_alarms"] * cost_false_alarm
    )
    return out


def best_threshold(curve: pd.DataFrame) -> pd.Series:
    """Row of ``curve`` with the lowest ``total_cost`` (ties: first row).

    Args:
        curve: a curve already passed through :func:`expected_cost`.

    Returns:
        The chosen row as a Series.

    Raises:
        ValueError: if ``total_cost`` is missing (run expected_cost first).
    """
    if "total_cost" not in curve.columns:
        raise ValueError("curve has no 'total_cost' - run expected_cost first")
    if curve.empty:
        raise ValueError("curve is empty")
    return curve.loc[curve["total_cost"].idxmin()]
