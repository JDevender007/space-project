"""Every figure for the paper (BUILD_PROMPT Step 3 and Step 9).

Rules (AGENTS.md section 6): 300 dpi PNG, axis labels with units,
readable in black and white, saved into ``outputs/figures/`` (FIG_DIR).
All logic lives here; notebooks and train.py only call these functions.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe; notebook display uses saved PNGs

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (  # noqa: E402
    FIG_DIR,
    FINAL_MAX_TCA,
    FLOOR,
    HIGH_RISK,
    INPUT_MIN_TCA,
)

logger = logging.getLogger(__name__)

# One consistent look: large enough fonts to survive 300 dpi scaling,
# linestyles/markers so every figure is readable when printed in B&W.
plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save(fig: plt.Figure, name: str) -> Path:
    """Save ``fig`` as a 300 dpi PNG in FIG_DIR and close it.

    Args:
        fig: the matplotlib figure to save.
        name: file name, e.g. ``eda_risk_hist.png``.

    Returns:
        The full path written.
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("wrote %s", path)
    return path


def eda_risk_hist(final_risk: pd.Series | np.ndarray) -> Path:
    """Histogram of final (per-event) risk with the -30 floor called out.

    Args:
        final_risk: risk of the last CDM of each labelled event
            (log10 probability).

    Returns:
        Path of the saved PNG.
    """
    values = np.asarray(final_risk, dtype=float)
    n_floor = int((values <= -30).sum())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.arange(-30.5, -0.9, 0.5)
    ax.hist(values, bins=bins, color="0.35", edgecolor="black", linewidth=0.4)
    ax.axvline(
        HIGH_RISK,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"high-risk threshold ({HIGH_RISK:g})",
    )
    ax.annotate(
        f"{n_floor:,} events at the -30 floor\n({n_floor / values.size * 100:.1f}%)",
        xy=(-30, ax.get_ylim()[1] * 0.9),
        xytext=(-28.5, ax.get_ylim()[1] * 0.75),
        arrowprops={"arrowstyle": "->", "lw": 0.8},
        fontsize=9,
    )
    ax.set_xlabel("Final risk, log10(collision probability)")
    ax.set_ylabel("Number of events")
    ax.set_title("Distribution of final conjunction risk")
    ax.legend(loc="upper right")
    return _save(fig, "eda_risk_hist.png")


def eda_cdms_per_event(counts: pd.Series | np.ndarray) -> Path:
    """Histogram of the number of CDMs received per event.

    Args:
        counts: CDM count for each event.

    Returns:
        Path of the saved PNG.
    """
    values = np.asarray(counts, dtype=int)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(
        values,
        bins=np.arange(0.5, values.max() + 1.5, 1),
        color="0.55",
        edgecolor="black",
        linewidth=0.4,
    )
    median = float(np.median(values))
    ax.axvline(
        median,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"median = {median:g}",
    )
    ax.set_xlabel("CDMs received per event")
    ax.set_ylabel("Number of events")
    ax.set_title("How many CDMs does one event produce?")
    ax.legend()
    return _save(fig, "eda_cdms_per_event.png")


def eda_time_to_tca(cdms: pd.DataFrame) -> Path:
    """Histogram of time_to_tca over all CDMs, marking the 1- and 2-day rules.

    Args:
        cdms: full CDM frame with a time_to_tca column (days).

    Returns:
        Path of the saved PNG.
    """
    values = cdms["time_to_tca"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(
        values,
        bins=np.arange(0, 7.1, 0.25),
        color="0.45",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.axvline(
        INPUT_MIN_TCA,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"input cut-off ({INPUT_MIN_TCA:g} d)",
    )
    ax.axvline(
        FINAL_MAX_TCA,
        color="black",
        linestyle=":",
        linewidth=1.5,
        label=f"labelling cut-off ({FINAL_MAX_TCA:g} d)",
    )
    ax.set_xlabel("Time to closest approach (days)")
    ax.set_ylabel("Number of CDMs")
    ax.set_title("When CDMs arrive relative to TCA")
    ax.legend()
    return _save(fig, "eda_time_to_tca.png")


def eda_missing(cdms: pd.DataFrame, top_n: int = 20) -> Path:
    """Horizontal bar chart of the ``top_n`` columns with most missing values.

    Args:
        cdms: full CDM frame.
        top_n: how many columns to show.

    Returns:
        Path of the saved PNG.
    """
    missing_pct = cdms.isna().mean().sort_values(ascending=False).head(top_n) * 100
    missing_pct = missing_pct.iloc[::-1]  # largest on top

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(
        missing_pct.index,
        missing_pct.values,
        color="0.5",
        edgecolor="black",
        linewidth=0.4,
    )
    for y, v in enumerate(missing_pct.values):
        if v > 0:
            ax.text(v + 0.5, y, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Missing values (%)")
    ax.set_ylabel("Column")
    ax.set_title(f"{top_n} columns with the most missing values")
    ax.set_xlim(0, min(100, missing_pct.max() * 1.15 + 1))
    return _save(fig, "eda_missing.png")


def eda_risk_paths(
    events: Sequence[dict],
    n_high: int = 6,
    n_low: int = 6,
    seed: int = 42,
) -> Path:
    """Risk against time_to_tca for a sample of high- and low-risk events.

    The x-axis is reversed so the time of closest approach sits on the
    right, the way conjunction analysts read these plots.

    Args:
        events: event dicts from ``src.data.build_events`` (labelled).
        n_high: number of events ending at or above the high-risk threshold.
        n_low: number of events ending below it.
        seed: sampling seed.

    Returns:
        Path of the saved PNG.
    """
    rng = np.random.default_rng(seed)
    high = [e for e in events if not np.isnan(e["target"]) and e["target"] >= HIGH_RISK]
    low = [e for e in events if not np.isnan(e["target"]) and e["target"] < HIGH_RISK]

    chosen: list[tuple[dict, bool]] = []
    if high:
        pick = rng.choice(len(high), size=min(n_high, len(high)), replace=False)
        chosen += [(high[i], True) for i in pick]
    if low:
        pick = rng.choice(len(low), size=min(n_low, len(low)), replace=False)
        chosen += [(low[i], False) for i in pick]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for event, is_high in chosen:
        inputs = event["inputs"]
        ax.plot(
            inputs["time_to_tca"],
            np.maximum(inputs["risk"], FLOOR),
            marker="o",
            markersize=3,
            linewidth=1.0,
            linestyle="-" if is_high else "--",
            color="black" if is_high else "0.55",
            alpha=0.85,
            label=("ends high-risk" if is_high else "ends low-risk"),
        )
    ax.axvline(
        INPUT_MIN_TCA,
        color="black",
        linestyle=":",
        linewidth=1.2,
        label=f"input cut-off ({INPUT_MIN_TCA:g} d)",
    )
    ax.axhline(HIGH_RISK, color="black", linestyle="-.", linewidth=1.0)
    ax.invert_xaxis()  # TCA on the right
    ax.set_xlabel("Time to closest approach (days, reversed)")
    ax.set_ylabel("Risk, log10(collision probability)")
    ax.set_title("Risk trajectories of example events")
    handles, labels = ax.get_legend_handles_labels()
    # keep one entry per legend label
    seen: dict[str, object] = dict(zip(labels, handles))
    ax.legend(seen.values(), seen.keys(), fontsize=8, loc="best")
    return _save(fig, "eda_risk_paths.png")


def eda_latest_vs_final(events: Sequence[dict]) -> Path:
    """Scatter of the latest input risk against the true final risk.

    Shows how strong the latest-risk baseline (LRP) is: points on the
    y = x line mean the latest CDM already had the answer.

    Args:
        events: labelled event dicts from ``src.data.build_events``.

    Returns:
        Path of the saved PNG.
    """
    latest: list[float] = []
    final: list[float] = []
    for event in events:
        inputs = event["inputs"]
        if inputs.empty or np.isnan(event["target"]):
            continue
        last_input = inputs.loc[inputs["time_to_tca"].idxmin()]
        latest.append(max(float(last_input["risk"]), FLOOR))
        final.append(max(float(event["target"]), FLOOR))

    x = np.asarray(latest)
    y = np.asarray(final)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(x, y, s=8, alpha=0.35, color="0.3", edgecolors="none")
    lo = FLOOR - 0.5
    ax.plot([lo, -1], [lo, -1], color="black", linestyle="--", linewidth=1.2, label="y = x")
    ax.axhline(HIGH_RISK, color="black", linestyle=":", linewidth=1.0)
    ax.axvline(HIGH_RISK, color="black", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Latest input risk, log10(probability)")
    ax.set_ylabel("Final risk, log10(probability)")
    ax.set_title("Latest-risk baseline: how close is the last CDM?")
    ax.legend(loc="upper left")
    return _save(fig, "eda_latest_vs_final.png")


def summary_table(cdms: pd.DataFrame, events: Sequence[dict]) -> pd.DataFrame:
    """Build the EDA summary table printed by the notebook.

    Args:
        cdms: full CDM frame.
        events: labelled event dicts (as produced with require_target=True).

    Returns:
        DataFrame with one row of dataset statistics.
    """
    targets = np.array([e["target"] for e in events], dtype=float)
    counts = pd.Series([len(e["inputs"]) for e in events])
    n_high = int((targets >= HIGH_RISK).sum())
    return pd.DataFrame(
        [
            {
                "events_in_file": int(cdms["event_id"].nunique()),
                "cdms": int(len(cdms)),
                "labelled_events": len(events),
                "high_risk_events": n_high,
                "pct_final_risk_le_-30": float((targets <= -30).mean() * 100),
                "median_cdms_per_event": float(counts.median()),
            }
        ]
    )
