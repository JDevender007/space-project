"""Module 1: load CDMs and build events (BUILD_PROMPT Step 2).

Event rules (AGENTS.md section 5):
- inputs  = CDMs with time_to_tca >= INPUT_MIN_TCA (2 days)
- target  = risk of the CDM with the smallest time_to_tca
- a labelled event needs that last CDM to have time_to_tca < 1 day
- splits are made BY EVENT so no event_id can appear in both sets
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import FINAL_MAX_TCA, HIGH_RISK, INPUT_MIN_TCA, RANDOM_STATE, TEST_SIZE

logger = logging.getLogger(__name__)

#: columns every Kelvins CDM file must contain
REQUIRED_COLUMNS: frozenset[str] = frozenset({"event_id", "time_to_tca", "risk"})

#: columns produced by make_synthetic_cdms (Kelvins-like, NOT physical)
SYNTHETIC_COLUMNS: tuple[str, ...] = (
    "event_id",
    "time_to_tca",
    "mission_id",
    "risk",
    "max_risk_estimate",
    "max_risk_scaling",
    "miss_distance",
    "relative_speed",
    "relative_position_r",
    "relative_position_t",
    "relative_position_n",
    "t_sigma_r",
    "t_sigma_t",
    "t_sigma_n",
    "c_sigma_r",
    "c_sigma_t",
    "c_sigma_n",
    "c_object_type",
    "t_span",
    "c_span",
    "F10",
    "AP",
)


def load_cdms(path: str | Path) -> pd.DataFrame:
    """Read one Kelvins-format CDM CSV.

    Args:
        path: path to a CSV file with at least event_id, time_to_tca, risk.

    Returns:
        The full DataFrame as stored on disk (no modification).

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        ValueError: if any required column is missing; the message names
            the missing columns.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CDM file not found: {path}")

    df = pd.read_csv(path)
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(
            f"{path} is missing required column(s): {missing}. "
            f"Required: {sorted(REQUIRED_COLUMNS)}"
        )
    logger.info("loaded %s: %d CDMs, %d columns", path.name, len(df), df.shape[1])
    return df


def load_test_cdms(path: str | Path) -> pd.DataFrame:
    """Load a test CDM csv, merging the official answer key when present.

    The Kelvins test set ships as two files: ``test_data.csv`` (input
    CDMs, no labels) and ``test_data_private.csv`` (one final CDM per
    event, with ``true_risk`` instead of ``risk``).  ``true_risk`` is
    renamed to ``risk``, and when ``path`` is one of those two files the
    sibling is merged in as well, so the pair forms a fully labelled test
    set.  Note that ``event_id`` is only unique WITHIN one file (both the
    train and test files start at 0), so ids from different files must
    never be used to match events -- see ``event_fingerprint``.

    Args:
        path: a CDM csv; either labelled (``risk`` or ``true_risk``) or
            one half of the official test pair.

    Returns:
        The merged DataFrame (exact duplicate rows dropped).

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        ValueError: if no risk column is available after the merge.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CDM file not found: {path}")

    frames = [pd.read_csv(path)]
    if path.name.startswith("test_data"):
        for sibling in ("test_data.csv", "test_data_private.csv"):
            other = path.with_name(sibling)
            if other.resolve() != path.resolve() and other.exists():
                frames.append(pd.read_csv(other))
                logger.info("merged sibling %s", sibling)
    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    if "true_risk" in df.columns:
        if "risk" in df.columns:
            # the answer-key rows carry true_risk where inputs have none
            df["risk"] = df["risk"].fillna(df["true_risk"])
            df = df.drop(columns="true_risk")
        else:
            df = df.rename(columns={"true_risk": "risk"})

    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(
            f"{path} is missing required column(s): {missing} "
            "(no 'risk' or 'true_risk' column found). "
            f"Required: {sorted(REQUIRED_COLUMNS)}"
        )
    logger.info("loaded test CDMs from %s: %d rows", path.name, len(df))
    return df


def event_fingerprint(event: dict) -> tuple[int, tuple[float, ...]]:
    """Identity of an event from its input CDMs, independent of event_id.

    ``event_id`` is file-local, so detecting overlap between two files
    (e.g. --train and --test) must compare CDM content: the number of
    input CDMs and their sorted ``time_to_tca`` values (rounded to
    1e-6 days, about 0.09 s).

    Args:
        event: event dict as returned by ``build_events``.

    Returns:
        ``(n_input_cdms, sorted_times_to_tca)``.
    """
    t = np.sort(
        np.round(event["inputs"]["time_to_tca"].to_numpy(dtype=float), 6)
    )
    return (int(t.size), tuple(float(v) for v in t))


def build_events(
    cdms: pd.DataFrame,
    input_min_tca: float = INPUT_MIN_TCA,
    final_max_tca: float = FINAL_MAX_TCA,
    require_target: bool = True,
) -> list[dict]:
    """Group CDMs into events and apply the Kelvins labelling rules.

    The frame is sorted by event_id then time_to_tca descending (far to
    near TCA) so the last row of each group is the closest approach.

    Args:
        cdms: CDM frame containing event_id, time_to_tca and risk.
        input_min_tca: minimum time_to_tca (days) for a CDM to be an input.
        final_max_tca: a CDM closer than this (days) makes the event
            labelled; its risk becomes the target.
        require_target: drop events that have no CDM under
            ``final_max_tca`` days.

    Returns:
        One dict per surviving event with keys ``event_id`` (scalar),
        ``inputs`` (DataFrame of input CDMs, index reset) and ``target``
        (float risk of the last CDM, or NaN when the event is unlabelled).

    Raises:
        ValueError: if required columns are missing.
    """
    missing = sorted(REQUIRED_COLUMNS - set(cdms.columns))
    if missing:
        raise ValueError(f"cdms is missing required column(s): {missing}")

    ordered = cdms.sort_values(
        ["event_id", "time_to_tca"], ascending=[True, False], kind="mergesort"
    )

    events: list[dict] = []
    n_unlabelled = 0
    n_no_inputs = 0

    for event_id, group in ordered.groupby("event_id", sort=True):
        # last CDM = the row with the smallest time_to_tca; positional
        # (argmin) because a concatenated frame can have duplicate index
        # labels, where .loc[idxmin()] would return several rows
        last = group.iloc[int(group["time_to_tca"].argmin())]
        has_target = bool(last["time_to_tca"] < final_max_tca)

        if not has_target:
            n_unlabelled += 1
            if require_target:
                continue

        inputs = group[group["time_to_tca"] >= input_min_tca]
        if inputs.empty:
            n_no_inputs += 1
            continue

        target = float(last["risk"]) if has_target else float("nan")
        events.append(
            {
                "event_id": event_id,
                "inputs": inputs.reset_index(drop=True),
                "target": target,
            }
        )

    logger.info(
        "built %d events (skipped %d unlabelled, %d without inputs)",
        len(events),
        n_unlabelled if require_target else 0,
        n_no_inputs,
    )
    return events


def make_synthetic_cdms(n_events: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate Kelvins-like fake CDMs for testing.

    The values are NOT physical: they only reproduce the *shape* of the
    real data (3-20 CDMs per event, time_to_tca between 0.05 and 7 days,
    about 45% of events stuck at risk -30, the rest a random walk clipped
    to [-30, -1]). Never use this for reported results.

    Args:
        n_events: number of synthetic events.
        seed: seed for numpy's Generator (reproducible).

    Returns:
        A DataFrame with the columns in ``SYNTHETIC_COLUMNS``.
    """
    rng = np.random.default_rng(seed)
    missions = ["SAT_A", "SAT_B", "SAT_C", "SAT_D", "SAT_E"]
    object_types = ["DEBRIS", "PAYLOAD", "ROCKET BODY", "UNKNOWN"]

    rows: list[dict] = []
    for event_id in range(n_events):
        n_cdms = int(rng.integers(3, 21))
        # spread between 0.05 and 7 days, far to near TCA (descending)
        time_to_tca = np.sort(rng.uniform(0.05, 7.0, n_cdms))[::-1]

        if rng.random() < 0.45:
            risk = np.full(n_cdms, -30.0)
        else:
            start = rng.uniform(-14.0, -3.0)
            risk = np.clip(start + np.cumsum(rng.normal(0.0, 0.8, n_cdms)), -30.0, -1.0)

        mission = rng.choice(missions)
        obj_type = rng.choice(object_types)

        for i in range(n_cdms):
            rows.append(
                {
                    "event_id": event_id,
                    "time_to_tca": time_to_tca[i],
                    "mission_id": mission,
                    "risk": risk[i],
                    "max_risk_estimate": float(np.clip(risk[i] + rng.normal(0, 1), -30, -1)),
                    "max_risk_scaling": float(rng.uniform(1.0, 2.0)),
                    "miss_distance": float(rng.uniform(0.1, 500.0)),
                    "relative_speed": float(rng.uniform(0.5, 15.0)),
                    "relative_position_r": float(rng.normal(0, 10)),
                    "relative_position_t": float(rng.normal(0, 10)),
                    "relative_position_n": float(rng.normal(0, 10)),
                    "t_sigma_r": float(rng.lognormal(0, 1)),
                    "t_sigma_t": float(rng.lognormal(0, 1)),
                    "t_sigma_n": float(rng.lognormal(0, 1)),
                    "c_sigma_r": float(rng.lognormal(0, 1)),
                    "c_sigma_t": float(rng.lognormal(0, 1)),
                    "c_sigma_n": float(rng.lognormal(0, 1)),
                    "c_object_type": obj_type,
                    "t_span": float(rng.uniform(0.5, 7.0)),
                    "c_span": float(rng.uniform(0.5, 7.0)),
                    "F10": float(rng.normal(150, 20)),
                    "AP": float(rng.normal(5, 3)),
                }
            )

    df = pd.DataFrame(rows, columns=list(SYNTHETIC_COLUMNS))
    logger.info("made %d synthetic CDMs across %d events", len(df), n_events)
    return df


def event_split(
    events: Sequence[dict],
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_STATE,
) -> tuple[list[dict], list[dict]]:
    """Split events into train/test, stratified by the high-risk label.

    The split unit is the EVENT: one event_id never appears on both sides,
    which is what keeps CDMs of the same conjunction from leaking.

    Args:
        events: list of event dicts as returned by ``build_events``.
        test_size: fraction of events assigned to the test set.
        seed: random state for reproducibility.

    Returns:
        ``(train_events, test_events)`` preserving the input dict shape.

    Raises:
        ValueError: if there are fewer than 2 events, or one of the
            strata has a single member (stratification impossible).
    """
    if len(events) < 2:
        raise ValueError(f"need at least 2 events to split, got {len(events)}")

    labels = np.array(
        [
            1 if (not np.isnan(e["target"]) and e["target"] >= HIGH_RISK) else 0
            for e in events
        ],
        dtype=int,
    )
    counts = np.bincount(labels, minlength=2)
    stratify: np.ndarray | None = labels
    if counts.min() < 2:
        logger.warning(
            "stratification disabled: class counts are %s (need >= 2 per class)",
            counts.tolist(),
        )
        stratify = None

    indices = np.arange(len(events))
    train_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=stratify
    )

    train_events = [events[i] for i in train_idx]
    test_events = [events[i] for i in test_idx]
    logger.info(
        "event split: %d train / %d test (seed=%d, test_size=%g)",
        len(train_events),
        len(test_events),
        seed,
        test_size,
    )
    return train_events, test_events


def count_labels(events: Iterable[dict]) -> tuple[int, int]:
    """Return ``(n_labelled, n_high_risk)`` for a list of events.

    An event is labelled when its target is not NaN; it is high risk when
    the target is >= HIGH_RISK (-6).
    """
    n_labelled = 0
    n_high = 0
    for event in events:
        target = event["target"]
        if np.isnan(target):
            continue
        n_labelled += 1
        if target >= HIGH_RISK:
            n_high += 1
    return n_labelled, n_high
