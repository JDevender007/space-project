"""Module 2: feature engineering (BUILD_PROMPT Step 4).

One row per event, built ONLY from input CDMs (``time_to_tca >= INPUT_MIN_TCA``).
The target CDM (closer than 1 day) never contributes a feature, and
``event_features`` re-applies the input rule itself so a mis-built event
can never leak a forbidden CDM (AGENTS.md rule 2).

Three feature groups (50 columns, fixed order -- ``FEATURE_COLUMNS``):

1. ``last_*``  -- 32 values copied verbatim from the LAST input CDM
   (the one closest to TCA) when the source column exists.
2. ``type_*``  -- 5 one-hot columns from the last CDM's ``c_object_type``.
3. history     -- 13 trajectory features over ALL input CDMs (means, jumps,
   least-squares slopes against -time_to_tca, span, floor flag, ratios).

Missing values stay NaN on purpose: HistGradientBoosting imputes natively.
Ratios guard against a zero denominator (returns NaN instead of inf).
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

from src.config import DATA_FLOOR, INPUT_MIN_TCA

logger = logging.getLogger(__name__)

#: copied from the LAST input CDM as ``last_<col>`` (only if the column exists)
LATEST_COLS: tuple[str, ...] = (
    "risk",
    "max_risk_estimate",
    "max_risk_scaling",
    "time_to_tca",
    "miss_distance",
    "relative_speed",
    "relative_position_r",
    "relative_position_t",
    "relative_position_n",
    "relative_velocity_r",
    "relative_velocity_t",
    "relative_velocity_n",
    "t_sigma_r",
    "t_sigma_t",
    "t_sigma_n",
    "c_sigma_r",
    "c_sigma_t",
    "c_sigma_n",
    "c_position_covariance_det",
    "t_position_covariance_det",
    "t_span",
    "c_span",
    "c_cd_area_over_mass",
    "c_obs_used",
    "c_weighted_rms",
    "t_h_per",
    "c_h_per",
    "F10",
    "F3M",
    "SSN",
    "AP",
    "mission_id",
)

#: one-hot columns from the last input CDM's ``c_object_type``
TYPE_COLS: tuple[str, ...] = (
    "type_DEBRIS",
    "type_PAYLOAD",
    "type_ROCKET_BODY",
    "type_UNKNOWN",
    "type_TBA",
)

#: trajectory (history) features computed over ALL input CDMs
HISTORY_COLS: tuple[str, ...] = (
    "n_cdms",
    "risk_mean",
    "risk_std",
    "risk_min",
    "risk_max",
    "risk_first",
    "risk_last_jump",
    "risk_slope",
    "tca_span",
    "is_floor_risk",
    "miss_slope",
    "miss_ratio",
    "c_sigma_t_ratio",
)

#: canonical column order: last_* + type_* + history (50 features)
FEATURE_COLUMNS: tuple[str, ...] = (
    tuple(f"last_{c}" for c in LATEST_COLS) + TYPE_COLS + HISTORY_COLS
)


def _least_squares_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of ``y`` on ``x``.

    Returns 0.0 when the slope is undefined (fewer than 2 points, or no
    spread in ``x``); NaN in ``y`` propagates to NaN (missing stays NaN).
    """
    if x.size < 2:
        return 0.0
    dx = x - x.mean()
    denom = float((dx * dx).sum())
    if not np.isfinite(denom) or denom <= 0.0:
        return 0.0
    return float((dx * (y - y.mean())).sum() / denom)


def _one_hot_type(value: object) -> dict[str, float]:
    """One-hot encode one ``c_object_type`` value into ``TYPE_COLS``.

    Known types get 1.0 on their column and 0.0 elsewhere; a value that is
    known but not listed gets all 0.0; a missing value gets all NaN
    (type unknown -> HistGradientBoosting treats NaN as "no information").
    """
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return {c: np.nan for c in TYPE_COLS}
    key = f"type_{str(value).strip().upper().replace(' ', '_')}"
    if key in TYPE_COLS:
        return {c: (1.0 if c == key else 0.0) for c in TYPE_COLS}
    return {c: 0.0 for c in TYPE_COLS}


def event_features(event: dict) -> dict[str, object]:
    """Build the 50-feature vector for ONE event.

    Only input CDMs are used: the frame is re-filtered to
    ``time_to_tca >= INPUT_MIN_TCA`` (defence in depth -- AGENTS.md rule 2)
    and sorted far -> near TCA, so ``iloc[0]`` is the first CDM received
    and ``iloc[-1]`` the last one before the labelling window.

    Args:
        event: dict with an ``inputs`` DataFrame (the event's CDMs), as
            produced by ``src.data.build_events``.

    Returns:
        dict keyed exactly by ``FEATURE_COLUMNS``. Missing source columns,
        undefined ratios (zero denominator) and unknown object types stay
        NaN; ``n_cdms`` is 0 with everything else NaN when no input CDM
        survives the filter.

    Raises:
        KeyError: if ``event`` has no ``inputs`` or ``inputs`` lacks the
            required ``time_to_tca`` / ``risk`` columns.
    """
    feats: dict[str, object] = dict.fromkeys(FEATURE_COLUMNS, np.nan)

    inputs = event["inputs"]
    valid = inputs[inputs["time_to_tca"] >= INPUT_MIN_TCA]
    valid = valid.sort_values("time_to_tca", ascending=False, kind="mergesort")

    n = len(valid)
    feats["n_cdms"] = float(n)
    if n == 0:
        return feats

    times = valid["time_to_tca"].to_numpy(dtype=float)
    first, last = valid.iloc[0], valid.iloc[-1]

    # group 1: verbatim copies from the last input CDM
    for col in LATEST_COLS:
        if col in valid.columns:
            feats[f"last_{col}"] = last[col]

    # group 2: object-type one-hot from the last input CDM
    if "c_object_type" in valid.columns:
        feats.update(_one_hot_type(last["c_object_type"]))

    # group 3: trajectory features over all input CDMs
    risks = valid["risk"].to_numpy(dtype=float)
    feats["risk_mean"] = float(np.mean(risks))
    feats["risk_std"] = float(np.std(risks, ddof=1)) if n > 1 else np.nan
    feats["risk_min"] = float(np.min(risks))
    feats["risk_max"] = float(np.max(risks))
    feats["risk_first"] = float(risks[0])
    feats["risk_last_jump"] = float(risks[-1] - risks[-2]) if n > 1 else 0.0
    feats["risk_slope"] = _least_squares_slope(-times, risks)
    feats["tca_span"] = float(times[0] - times[-1])
    last_risk = risks[-1]
    feats["is_floor_risk"] = (
        np.nan if np.isnan(last_risk) else (1.0 if last_risk <= DATA_FLOOR else 0.0)
    )

    if "miss_distance" in valid.columns:
        miss = valid["miss_distance"].to_numpy(dtype=float)
        feats["miss_slope"] = _least_squares_slope(-times, miss)
        first_miss = miss[0]
        feats["miss_ratio"] = (
            np.nan if first_miss == 0 else float(miss[-1] / first_miss)
        )

    if "c_sigma_t" in valid.columns:
        sigma_t = valid["c_sigma_t"].to_numpy(dtype=float)
        first_sigma = sigma_t[0]
        feats["c_sigma_t_ratio"] = (
            np.nan if first_sigma == 0 else float(sigma_t[-1] / first_sigma)
        )

    return feats


def build_feature_table(
    events: Sequence[dict],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Stack per-event features into one numeric table.

    Args:
        events: event dicts from ``src.data.build_events``.

    Returns:
        ``(X, y, ids)`` -- X has exactly the ``FEATURE_COLUMNS`` order for
        ANY input list (column order never depends on the data), ``y`` is
        the float target array, ``ids`` the event-id array. Non-numeric
        leftovers (e.g. string mission ids in synthetic data) are coerced
        with ``pd.to_numeric`` so X is always numeric; missing source
        columns stay NaN by design.

    Raises:
        KeyError: if an event is malformed (see ``event_features``).
    """
    rows = [event_features(event) for event in events]
    X = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))
    for col in X.columns:
        if X[col].dtype == object:
            X[col] = pd.to_numeric(X[col], errors="coerce")
    y = np.asarray([event["target"] for event in events], dtype=float)
    ids = np.asarray([event["event_id"] for event in events])
    logger.info("feature table: %d events x %d features", len(X), X.shape[1])
    return X, y, ids
