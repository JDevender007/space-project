"""Official Kelvins challenge score and helpers (AGENTS.md section 5).

Functions (BUILD_PROMPT Step 5):
- ``f_beta(true_hr, pred_hr, beta=2.0)`` -- F-beta on the high-risk call.
- ``challenge_score(r_true, r_pred)`` -> dict with keys ``score``,
  ``mse_hr``, ``f2``, ``recall_hr``, ``precision_hr``, ``n_true_hr``.
- ``interval_coverage(y, lo, hi)`` -> {"coverage", "mean_width"}.

Score L = MSE_HR / F2 (lower is better). MSE_HR uses ONLY events whose
TRUE risk >= HIGH_RISK (-6.0). High risk for BOTH true and predicted
means value >= -6.0. F2 = 0 gives score = inf (never call anything
high-risk = infinitely bad under the challenge metric).
"""

from __future__ import annotations

import numpy as np

from src.config import CLIP_LOW, HIGH_RISK


def _as_float_array(values) -> np.ndarray:
    """Coerce input to a 1-D float array (NaN allowed, never raises)."""
    return np.asarray(values, dtype=float).ravel()


def f_beta(true_hr, pred_hr, beta: float = 2.0) -> float:
    """F-beta of the high-risk call, defaulting to F2.

    Args:
        true_hr: boolean array, event is truly high risk (risk >= -6).
        pred_hr: boolean array, event is predicted high risk.
        beta: beta of the F measure; beta=2 weights recall twice as
            much as precision (the challenge's choice).

    Returns:
        F-beta in [0, 1]; 0.0 when TP = 0 (also covers undefined
        precision/recall denominators).
    """
    true = np.asarray(true_hr, dtype=bool).ravel()
    pred = np.asarray(pred_hr, dtype=bool).ravel()
    tp = int(np.sum(true & pred))
    if tp == 0:
        return 0.0
    fp = int(np.sum(~true & pred))
    fn = int(np.sum(true & ~pred))
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    beta2 = beta * beta
    denom = beta2 * precision + recall
    if denom <= 0.0:
        return 0.0
    return float((1.0 + beta2) * precision * recall / denom)


def challenge_score(r_true, r_pred) -> dict[str, float]:
    """Official Kelvins score L = MSE_HR / F2 (lower is better).

    Args:
        r_true: true final risks (log10), one per event.
        r_pred: predicted risks (log10), same order.

    Returns:
        dict with keys:
        - ``score``: mse_hr / f2, ``inf`` when f2 = 0.
        - ``mse_hr``: mean squared error over events whose TRUE risk is
          high risk only; 0.0 when there are none.
        - ``f2``: F2 of the high-risk call (threshold -6 both sides).
        - ``recall_hr``: TP / (TP + FN); 0.0 when no true high-risk.
        - ``precision_hr``: TP / (TP + FP); 0.0 when nothing predicted.
        - ``n_true_hr``: number of truly high-risk events.

    Predictions below -6 are replaced by -6.001 first, per the official
    challenge rule (AGENTS.md section 5).
    """
    true = _as_float_array(r_true)
    pred = _as_float_array(r_pred)
    if true.shape != pred.shape:
        raise ValueError(
            f"r_true and r_pred must have the same length, "
            f"got {true.shape[0]} and {pred.shape[0]}"
        )
    # official rule (AGENTS.md section 5): predictions below -6 become
    # -6.001 before scoring -- idempotent for already-canonical inputs.
    pred = np.where(pred < HIGH_RISK, CLIP_LOW, pred)

    true_hr = true >= HIGH_RISK
    pred_hr = pred >= HIGH_RISK

    tp = int(np.sum(true_hr & pred_hr))
    fp = int(np.sum(~true_hr & pred_hr))
    fn = int(np.sum(true_hr & ~pred_hr))
    n_true_hr = int(np.sum(true_hr))

    recall_hr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision_hr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f2 = f_beta(true_hr, pred_hr, beta=2.0)

    if n_true_hr > 0:
        errors = (true[true_hr] - pred[true_hr]) ** 2
        mse_hr = float(np.mean(errors))
    else:
        mse_hr = 0.0

    score = float("inf") if f2 == 0.0 else mse_hr / f2

    return {
        "score": score,
        "mse_hr": mse_hr,
        "f2": f2,
        "recall_hr": float(recall_hr),
        "precision_hr": float(precision_hr),
        "n_true_hr": n_true_hr,
    }


def interval_coverage(y, lo, hi) -> dict[str, float]:
    """Empirical coverage and mean width of a prediction interval.

    Args:
        y: true values.
        lo: lower bound per event (same length as ``y``).
        hi: upper bound per event (same length as ``y``).

    Returns:
        dict with ``coverage`` (fraction of events with lo <= y <= hi)
        and ``mean_width`` (mean of hi - lo). Empty input gives
        coverage 0.0 and width 0.0.
    """
    y_arr = _as_float_array(y)
    lo_arr = _as_float_array(lo)
    hi_arr = _as_float_array(hi)
    if not (y_arr.shape == lo_arr.shape == hi_arr.shape):
        raise ValueError(
            "y, lo and hi must have the same length, got "
            f"{y_arr.shape[0]}, {lo_arr.shape[0]}, {hi_arr.shape[0]}"
        )
    if y_arr.size == 0:
        return {"coverage": 0.0, "mean_width": 0.0}
    inside = (y_arr >= lo_arr) & (y_arr <= hi_arr)
    return {
        "coverage": float(np.mean(inside)),
        "mean_width": float(np.mean(hi_arr - lo_arr)),
    }
