"""Tests for Module 1 (src/data.py) -- BUILD_PROMPT Step 2."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FINAL_MAX_TCA, HIGH_RISK, INPUT_MIN_TCA
from src.data import (
    build_events,
    count_labels,
    event_fingerprint,
    event_split,
    load_cdms,
    load_test_cdms,
    make_synthetic_cdms,
)


def _events(seed: int = 42, n_events: int = 400) -> list[dict]:
    """Build events from synthetic CDMs (always labelled by construction)."""
    cdms = make_synthetic_cdms(n_events=n_events, seed=seed)
    return build_events(cdms, require_target=True)


def test_every_input_cdm_respects_min_tca() -> None:
    """No input CDM may be closer than INPUT_MIN_TCA days to TCA."""
    for event in _events():
        assert not event["inputs"].empty
        assert (event["inputs"]["time_to_tca"] >= INPUT_MIN_TCA).all()


def test_no_event_id_in_both_splits() -> None:
    """The split is by event: no event_id may appear on both sides."""
    events = _events()
    train, test = event_split(events, test_size=0.2, seed=42)
    train_ids = {e["event_id"] for e in train}
    test_ids = {e["event_id"] for e in test}
    assert train_ids.isdisjoint(test_ids)
    assert len(train) + len(test) == len(events)


def test_target_equals_risk_of_smallest_time_to_tca_row() -> None:
    """The target is the risk of the CDM closest to TCA."""
    cdms = make_synthetic_cdms(n_events=50, seed=7)
    events = build_events(cdms, require_target=True)
    assert events
    for event in events[:10]:
        group = cdms[cdms["event_id"] == event["event_id"]]
        last = group.loc[group["time_to_tca"].idxmin()]
        assert event["target"] == pytest.approx(float(last["risk"]))
        assert float(last["time_to_tca"]) < FINAL_MAX_TCA


def test_unlabelled_events_are_dropped_when_required() -> None:
    """Events with no CDM under 1 day vanish when require_target=True."""
    # event 0: ends 0.5 days out  -> labelled
    # event 1: ends 3.0 days out  -> unlabelled
    df = pd.DataFrame(
        {
            "event_id": [0, 0, 1, 1],
            "time_to_tca": [5.0, 0.5, 5.0, 3.0],
            "risk": [-20.0, -7.0, -20.0, -8.0],
        }
    )
    strict = build_events(df, require_target=True)
    assert [e["event_id"] for e in strict] == [0]

    loose = build_events(df, require_target=False)
    assert len(loose) == 2
    by_id = {e["event_id"]: e for e in loose}
    assert by_id[0]["target"] == pytest.approx(-7.0)
    assert np.isnan(by_id[1]["target"])


def test_events_without_input_cdms_are_skipped() -> None:
    """An event whose only CDM is inside the input window is dropped."""
    df = pd.DataFrame(
        {
            "event_id": [0, 0, 1],
            "time_to_tca": [1.5, 0.4, 6.0],  # event 0 has no CDM >= 2 days
            "risk": [-20.0, -7.0, -12.0],
        }
    )
    events = build_events(df, require_target=False)
    assert [e["event_id"] for e in events] == [1]


def test_synthetic_cdms_reproducible_with_same_seed() -> None:
    """Same seed -> identical frame; different seed -> different frame."""
    a = make_synthetic_cdms(n_events=30, seed=42)
    b = make_synthetic_cdms(n_events=30, seed=42)
    c = make_synthetic_cdms(n_events=30, seed=43)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_synthetic_shape_and_rules() -> None:
    """Synthetic data obeys the Kelvins-like shape described in Step 2."""
    df = make_synthetic_cdms(n_events=200, seed=42)
    per_event = df.groupby("event_id").size()
    assert per_event.min() >= 3 and per_event.max() <= 20
    assert df["time_to_tca"].min() >= 0.05 and df["time_to_tca"].max() <= 7.0
    assert df["risk"].min() >= -30.0 and df["risk"].max() <= -1.0
    assert set(df["c_object_type"].unique()) <= {
        "DEBRIS",
        "PAYLOAD",
        "ROCKET BODY",
        "UNKNOWN",
    }

    # about 45% of events are stuck at -30
    stuck = df.groupby("event_id")["risk"].apply(lambda s: bool((s == -30.0).all()))
    assert 0.30 <= stuck.mean() <= 0.60

    # every event must be buildable (some end inside 1 day)
    events = build_events(df, require_target=True)
    n_labelled, _ = count_labels(events)
    assert n_labelled == len(events)


def test_event_split_stratifies_high_risk() -> None:
    """Both sides keep a similar high-risk share (within reason)."""
    events = _events(n_events=600)
    train, test = event_split(events, test_size=0.2, seed=42)
    _, train_high = count_labels(train)
    _, test_high = count_labels(test)
    total_high = train_high + test_high
    assert total_high > 0
    assert abs(test_high / len(test) - total_high / len(events)) < 0.05


def test_load_cdms_missing_column_raises(tmp_path) -> None:
    """load_cdms names the missing required columns."""
    bad = tmp_path / "bad.csv"
    bad.write_text("event_id,risk\n0,-10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="time_to_tca"):
        load_cdms(bad)


def test_load_cdms_missing_file_raises(tmp_path) -> None:
    """load_cdms raises FileNotFoundError for an absent path."""
    with pytest.raises(FileNotFoundError):
        load_cdms(tmp_path / "nope.csv")


def test_build_events_survives_duplicate_index_labels() -> None:
    """Concatenated frames can repeat index labels; the target must still
    be the risk of the CDM with the smallest time_to_tca."""
    cdms = pd.DataFrame(
        {
            "event_id": [0, 0, 0, 0],
            "time_to_tca": [4.0, 2.5, 0.5, 3.0],
            "risk": [-9.0, -8.0, -6.5, -8.5],
        },
        index=[0, 0, 0, 0],       # duplicated labels on purpose
    )
    events = build_events(cdms)
    assert len(events) == 1
    assert events[0]["target"] == pytest.approx(-6.5)
    assert len(events[0]["inputs"]) == 3          # the final CDM is not an input


def test_load_cdms_reads_real_train_file() -> None:
    """The real train file loads and contains all required columns."""
    from src import config

    path = (
        config.DATA_DIR
        / "Collision Avoidance Challenge - Dataset"
        / "kelvins_competition_data"
        / "train_data.csv"
    )
    if not path.exists():
        pytest.skip("dataset not downloaded")
    df = load_cdms(path)
    assert {"event_id", "time_to_tca", "risk"} <= set(df.columns)
    assert len(df) == 162_634


# ---------------------------------------------------------------------------
# load_test_cdms / event_fingerprint -- official test pair and overlap guard
# ---------------------------------------------------------------------------


def test_load_test_cdms_merges_official_pair(tmp_path) -> None:
    """test_data.csv (inputs) + test_data_private.csv (true_risk key)."""
    public = tmp_path / "test_data.csv"
    private = tmp_path / "test_data_private.csv"
    public.write_text(
        "event_id,time_to_tca,risk\n0,4.0,-9.0\n0,3.0,-8.5\n", encoding="utf-8"
    )
    private.write_text(
        "event_id,time_to_tca,true_risk\n0,0.2,-6.5\n", encoding="utf-8"
    )
    df = load_test_cdms(public)
    assert len(df) == 3
    assert "risk" in df.columns and "true_risk" not in df.columns
    # the final CDM is present, so the event is now labelled
    events = build_events(df)
    assert len(events) == 1
    assert events[0]["target"] == pytest.approx(-6.5)


def test_load_test_cdms_private_file_alone_gets_inputs(tmp_path) -> None:
    """Passing the private key alone merges the public inputs too."""
    public = tmp_path / "test_data.csv"
    private = tmp_path / "test_data_private.csv"
    public.write_text(
        "event_id,time_to_tca,risk\n0,4.0,-9.0\n", encoding="utf-8"
    )
    private.write_text(
        "event_id,time_to_tca,true_risk\n0,0.2,-6.5\n", encoding="utf-8"
    )
    df = load_test_cdms(private)
    assert len(df) == 2
    assert set(df["time_to_tca"]) == {4.0, 0.2}


def test_load_test_cdms_without_risk_column_raises(tmp_path) -> None:
    bad = tmp_path / "other.csv"
    bad.write_text("event_id,time_to_tca\n0,4.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="risk"):
        load_test_cdms(bad)


def test_event_fingerprint_ignores_event_id_but_not_content() -> None:
    """Same CDM content -> same fingerprint, whatever the event_id."""
    cdms = make_synthetic_cdms(n_events=50, seed=0)
    events = build_events(cdms)
    a = events[0]
    b = {
        "event_id": "another-file-local-id",
        "inputs": a["inputs"].copy(),
        "target": a["target"],
    }
    assert event_fingerprint(a) == event_fingerprint(b)

    different = events[1]
    assert event_fingerprint(a) != event_fingerprint(different)
