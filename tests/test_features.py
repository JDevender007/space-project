"""Tests for src/features.py (BUILD_PROMPT Step 4).

Hand-worked cases only -- every expected number is computed by hand from
the synthetic CDMs below (AGENTS.md rule 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import INPUT_MIN_TCA
from src.data import make_synthetic_cdms
from src.features import (
    FEATURE_COLUMNS,
    LATEST_COLS,
    TYPE_COLS,
    build_feature_table,
    event_features,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _event(cdm_rows: list[dict], event_id: str = "ev1") -> dict:
    """Wrap raw CDM rows into an event dict like src.data.build_events."""
    frame = pd.DataFrame(cdm_rows)
    frame["time_to_tca"] = pd.to_numeric(frame["time_to_tca"])
    frame["risk"] = pd.to_numeric(frame["risk"])
    return {"event_id": event_id, "inputs": frame, "target": 1.0}


# a hand-made event: 3 input CDMs, times 6 / 4 / 2 days before TCA
THREE_CDM_EVENT = _event(
    [
        {"time_to_tca": 6.0, "risk": -30.0, "miss_distance": 100.0,
         "c_object_type": "DEBRIS", "c_sigma_t": 10.0},
        {"time_to_tca": 4.0, "risk": -20.0, "miss_distance": 80.0,
         "c_object_type": "DEBRIS", "c_sigma_t": 20.0},
        {"time_to_tca": 2.0, "risk": -10.0, "miss_distance": 60.0,
         "c_object_type": "DEBRIS", "c_sigma_t": 40.0},
    ]
)


# ---------------------------------------------------------------------------
# structure
# ---------------------------------------------------------------------------


def test_feature_columns_are_exactly_50_and_fixed():
    """32 last_* + 5 type_* + 13 history = 50, in the documented order."""
    expected = (
        [f"last_{c}" for c in LATEST_COLS] + list(TYPE_COLS) + [
            "n_cdms", "risk_mean", "risk_std", "risk_min", "risk_max",
            "risk_first", "risk_last_jump", "risk_slope", "tca_span",
            "is_floor_risk", "miss_slope", "miss_ratio", "c_sigma_t_ratio",
        ]
    )
    assert list(FEATURE_COLUMNS) == expected
    assert len(FEATURE_COLUMNS) == 50


def test_column_order_identical_for_any_event_list():
    """Two different event lists must yield identical column order."""
    other = _event(
        [{"time_to_tca": 3.0, "risk": -5.0, "c_object_type": "PAYLOAD"}],
        event_id="ev2",
    )
    X1, _, _ = build_feature_table([THREE_CDM_EVENT])
    X2, _, _ = build_feature_table([other])
    assert list(X1.columns) == list(X2.columns) == list(FEATURE_COLUMNS)


def test_single_event_shapes():
    X, y, ids = build_feature_table([THREE_CDM_EVENT])
    assert X.shape == (1, 50)
    assert y.shape == (1,)
    assert ids.tolist() == ["ev1"]


# ---------------------------------------------------------------------------
# hand-computed history features
# ---------------------------------------------------------------------------


def test_risk_mean_is_hand_computed():
    feats = event_features(THREE_CDM_EVENT)
    # (-30 + -20 + -10) / 3 = -20
    assert feats["risk_mean"] == pytest.approx(-20.0)


def test_risk_last_jump_is_hand_computed():
    feats = event_features(THREE_CDM_EVENT)
    # last - second-last = -10 - (-20) = +10
    assert feats["risk_last_jump"] == pytest.approx(10.0)


def test_risk_slope_sign_and_value():
    """Slope of risk against -time_to_tca: risk rises as TCA nears -> +."""
    feats = event_features(THREE_CDM_EVENT)
    # x = -time = [-6, -4, -2]; y = [-30, -20, -10]
    # least squares slope = cov(x,y)/var(x) = 10/2 = +5
    assert feats["risk_slope"] == pytest.approx(5.0)


def test_tca_span_and_n_cdms():
    feats = event_features(THREE_CDM_EVENT)
    assert feats["n_cdms"] == 3.0
    assert feats["tca_span"] == pytest.approx(4.0)  # 6 - 2


def test_floor_flag_is_one_for_floor_risk():
    feats = event_features(THREE_CDM_EVENT)
    # last input risk = -10 <= DATA_FLOOR (-30)?  -10 > -30 -> 0
    assert feats["is_floor_risk"] == 0.0

    floor_event = _event(
        [{"time_to_tca": 5.0, "risk": -30.0, "c_object_type": "PAYLOAD"}]
    )
    assert event_features(floor_event)["is_floor_risk"] == 1.0


def test_history_ratios_are_hand_computed():
    feats = event_features(THREE_CDM_EVENT)
    # miss: 60 / 100 = 0.6 ; c_sigma_t: 40 / 10 = 4.0
    assert feats["miss_ratio"] == pytest.approx(0.6)
    assert feats["c_sigma_t_ratio"] == pytest.approx(4.0)


def test_latest_cols_copied_from_last_input_cdm():
    feats = event_features(THREE_CDM_EVENT)
    # last input CDM is the one at time_to_tca = 2
    assert feats["last_risk"] == pytest.approx(-10.0)
    assert feats["last_time_to_tca"] == pytest.approx(2.0)
    assert feats["last_miss_distance"] == pytest.approx(60.0)


def test_object_type_one_hot_from_last_cdm():
    feats = event_features(THREE_CDM_EVENT)
    assert feats["type_DEBRIS"] == 1.0
    for col in TYPE_COLS:
        if col != "type_DEBRIS":
            assert feats[col] == 0.0


# ---------------------------------------------------------------------------
# single-CDM edge case
# ---------------------------------------------------------------------------


def test_single_cdm_event_jump_and_slope_are_zero():
    event = _event(
        [{"time_to_tca": 4.0, "risk": -12.0, "c_object_type": "UNKNOWN"}]
    )
    feats = event_features(event)
    assert feats["n_cdms"] == 1.0
    assert feats["risk_last_jump"] == 0.0
    assert feats["risk_slope"] == 0.0
    assert feats["tca_span"] == 0.0
    assert feats["risk_std"] != feats["risk_std"]  # NaN: undefined for n=1
    assert feats["type_UNKNOWN"] == 1.0


# ---------------------------------------------------------------------------
# leakage guard (AGENTS.md rule 2)
# ---------------------------------------------------------------------------


def test_target_cdm_never_contributes_a_feature():
    """A CDM with time_to_tca < 2 must be invisible to every feature.

    Strong form: the FULL feature dict of an event containing the
    forbidden CDM must equal the dict of the same event without it
    (n_cdms excepted -- it legitimately counts only the input CDMs).
    A partial leak (e.g. the CDM entering risk_mean or risk_std without
    being copied verbatim) fails this comparison.
    """
    inputs = [
        {"time_to_tca": 5.0, "risk": -30.0, "miss_distance": 100.0,
         "c_object_type": "DEBRIS", "c_sigma_t": 10.0},
        {"time_to_tca": 3.0, "risk": -12.0, "miss_distance": 40.0,
         "c_object_type": "DEBRIS", "c_sigma_t": 20.0},
    ]
    # the forbidden CDM: closer than the input window, extreme values
    forbidden = {"time_to_tca": 0.5, "risk": -59.9, "miss_distance": 1.0,
                 "c_object_type": "PAYLOAD", "c_sigma_t": 999.0}

    clean = event_features(_event(inputs))
    sneaky = event_features(_event(inputs + [forbidden]))

    assert sneaky["n_cdms"] == 2.0          # only the input CDMs count
    for col in FEATURE_COLUMNS:
        if col == "n_cdms":
            continue
        a, b = clean[col], sneaky[col]
        both_nan = a != a and b != b         # NaN-aware: NaN == NaN here
        assert both_nan or a == b, f"{col}: {a!r} != {b!r}"


def test_event_boundary_cdm_at_exactly_two_days_is_included():
    event = _event(
        [
            {"time_to_tca": 2.0, "risk": -7.0, "c_object_type": "TBA"},
            {"time_to_tca": 1.999, "risk": -59.9, "c_object_type": "TBA"},
        ]
    )
    feats = event_features(event)
    assert feats["n_cdms"] == 1.0
    assert feats["last_risk"] == pytest.approx(-7.0)


# ---------------------------------------------------------------------------
# guards: missing columns, zero denominators, NaN preservation
# ---------------------------------------------------------------------------


def test_missing_source_columns_stay_nan():
    """An event lacking optional columns yields NaN, not a KeyError."""
    event = {"event_id": "ev_min", "inputs": pd.DataFrame(
        {"time_to_tca": [4.0, 3.0], "risk": [-20.0, -10.0]}
    ), "target": 0.0}
    feats = event_features(event)
    assert feats["last_miss_distance"] != feats["last_miss_distance"]  # NaN
    assert feats["miss_ratio"] != feats["miss_ratio"]  # NaN
    assert feats["c_sigma_t_ratio"] != feats["c_sigma_t_ratio"]  # NaN
    for col in TYPE_COLS:
        assert feats[col] != feats[col]  # type unknown -> all NaN
    assert feats["risk_mean"] == pytest.approx(-15.0)  # core features work


def test_zero_denominator_gives_nan_not_inf():
    event = _event(
        [
            {"time_to_tca": 6.0, "risk": -30.0, "miss_distance": 0.0,
             "c_object_type": "DEBRIS", "c_sigma_t": 0.0},
            {"time_to_tca": 3.0, "risk": -20.0, "miss_distance": 50.0,
             "c_object_type": "DEBRIS", "c_sigma_t": 5.0},
        ]
    )
    feats = event_features(event)
    assert np.isnan(feats["miss_ratio"])
    assert np.isnan(feats["c_sigma_t_ratio"])


def test_synthetic_events_produce_full_numeric_table():
    """Round-trip through the real pipeline: synthetic CDMs -> features."""
    from src.data import build_events, count_labels

    # 30 synthetic events; build_events keeps only those with a final CDM
    # inside 1 day (some synthetic events have none) and all inputs >= 2 d
    events = build_events(make_synthetic_cdms(n_events=30))
    assert len(events) > 0
    n_labelled, _ = count_labels(events)
    assert n_labelled == len(events)  # require_target=True -> all labelled

    X, y, ids = build_feature_table(events)
    assert X.shape == (len(events), 50)
    assert list(X.columns) == list(FEATURE_COLUMNS)
    assert X.select_dtypes(include="object").empty  # all numeric
    assert y.shape == (len(events),)
    assert ids.shape == (len(events),)
    # no infinities may escape (NaN is allowed, inf is not)
    assert not np.isinf(X.to_numpy(dtype=float)).any()


def test_input_rule_constant_is_respected():
    assert INPUT_MIN_TCA == 2.0
