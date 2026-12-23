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


# ---------------------------------------------------------------------------
# Step 9: paper figures (train.py)
# ---------------------------------------------------------------------------


def results_bar(results: pd.DataFrame, lrp_score: float) -> Path:
    """Horizontal bar chart of the challenge score per model.

    Rows with a non-finite score (e.g. the constant baseline, whose F2
    is 0 and therefore score = inf) and rows labelled "published" (a
    different test set) are dropped.

    Args:
        results: DataFrame with ``model`` and ``score`` columns.
        lrp_score: our LRP score, drawn as a dashed reference line.

    Returns:
        Path of the saved PNG.
    """
    sub = results[
        np.isfinite(results["score"]) & ~results["model"].str.contains("published")
    ].copy()
    if sub.empty:
        raise ValueError("no finite, non-published scores to plot")
    sub = sub.sort_values("score", ascending=False)  # worst at bottom, best on top

    fig, ax = plt.subplots(figsize=(7.5, 0.65 * len(sub) + 2.6))
    colors = ["0.3" if "LRP" in m else "0.65" for m in sub["model"]]
    ax.barh(
        sub["model"],
        sub["score"],
        color=colors,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.axvline(
        lrp_score,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"LRP baseline ({lrp_score:.3f})",
    )
    span = float(sub["score"].max())
    for y, v in enumerate(sub["score"].to_numpy()):
        ax.text(v + span * 0.012, y, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0.0, span * 1.18)
    ax.set_xlabel("Challenge score on test set (lower is better)")
    ax.set_title("Model comparison against the LRP baseline")
    # upper right stays empty (the best bar ends far left); lower right
    # would sit on top of the LRP bar
    ax.legend(fontsize=8, loc="upper right")
    return _save(fig, "fig_results_bar.png")


def pred_vs_true(y_true, y_pred) -> Path:
    """Scatter of predicted against true final risk, both clipped at -10.

    The high-risk quadrant (both true and predicted >= -6) is shaded so
    true threats the model also calls high-risk sit inside it.

    Args:
        y_true: true final risks.
        y_pred: predicted final risks (same length).

    Returns:
        Path of the saved PNG.
    """
    t = np.maximum(np.asarray(y_true, dtype=float), FLOOR)
    p = np.maximum(np.asarray(y_pred, dtype=float), FLOOR)
    lo, hi = FLOOR - 0.5, 0.2

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.add_patch(
        plt.Rectangle(
            (HIGH_RISK, HIGH_RISK),
            hi - HIGH_RISK,
            hi - HIGH_RISK,
            facecolor="0.87",
            edgecolor="0.5",
            linewidth=0.5,
            zorder=0,
        )
    )
    ax.scatter(t, p, s=10, color="0.3", alpha=0.5, edgecolors="none", zorder=2)
    ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1.2,
            label="y = x", zorder=3)
    ax.axhline(HIGH_RISK, color="black", linestyle=":", linewidth=0.8, zorder=1)
    ax.axvline(HIGH_RISK, color="black", linestyle=":", linewidth=0.8, zorder=1)
    ax.text(
        HIGH_RISK + 0.15,
        hi - 0.35,
        "high-risk quadrant",
        fontsize=8,
        ha="left",
        va="top",
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("True final risk, log10(collision probability) (clipped at -10)")
    ax.set_ylabel("Predicted final risk, log10(collision probability) (clipped at -10)")
    ax.set_title("Predicted vs true final risk (test set)")
    ax.legend(loc="upper left", fontsize=9)
    return _save(fig, "fig_pred_vs_true.png")


def interval_examples(cases: Sequence[dict]) -> Path:
    """Small multiples: input risk path plus forecast and 90% band at TCA.

    Args:
        cases: up to 8 dicts with keys ``inputs`` (DataFrame with
            ``time_to_tca`` and ``risk``), ``point``, ``lo``, ``hi``,
            ``target`` (true final risk) and ``title``.

    Returns:
        Path of the saved PNG.
    """
    n = len(cases)
    if n == 0:
        raise ValueError("need at least one case")
    n_cols = min(4, n)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.6 * n_cols, 3.1 * n_rows), squeeze=False
    )

    for i, case in enumerate(cases):
        ax = axes[i // n_cols][i % n_cols]
        inputs = case["inputs"]
        ax.plot(
            inputs["time_to_tca"],
            np.maximum(inputs["risk"], FLOOR),
            marker="o",
            markersize=3,
            linewidth=1.0,
            color="0.35",
            label="input CDMs",
        )
        point, lo, hi = float(case["point"]), float(case["lo"]), float(case["hi"])
        ax.errorbar(
            0.0,
            point,
            yerr=[[max(point - lo, 0.0)], [max(hi - point, 0.0)]],
            fmt="D",
            markersize=5,
            color="black",
            elinewidth=1.5,
            capsize=4,
            label="forecast and 90% band",
        )
        target = case.get("target", np.nan)
        title = str(case.get("title", ""))
        if target is not None and not np.isnan(target):
            if float(target) >= FLOOR:
                ax.axhline(
                    float(target),
                    color="black",
                    linestyle="--",
                    linewidth=0.9,
                    label="true final risk",
                )
            else:
                # true value lies below the display floor: a clamped line
                # would claim a value the data does not have, so mark it
                title += " (off scale)"
        ax.axhline(HIGH_RISK, color="black", linestyle=":", linewidth=0.8)
        ax.axvline(0.0, color="black", linestyle=":", linewidth=0.8)
        xmax = float(inputs["time_to_tca"].max())
        ax.set_xlim(xmax + 0.15 * xmax, -0.6)  # TCA on the right
        ax.set_title(title, fontsize=9)
        if i % n_cols == 0:
            ax.set_ylabel("Risk, log10(collision probability)")
        if i >= (n_rows - 1) * n_cols:
            ax.set_xlabel("Time to closest approach (days, reversed)")
        if i == 0:
            ax.legend(fontsize=7, loc="best")

    fig.suptitle(
        "Input risk paths with the forecast and 90% band at TCA", fontsize=11
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, "fig_interval_examples.png")


def coverage_plot(targets: np.ndarray, achieved: dict[str, np.ndarray]) -> Path:
    """Target coverage against achieved coverage, with the ideal y = x line.

    Args:
        targets: target coverages (e.g. 0.5 .. 0.95).
        achieved: method name -> achieved coverage per target.

    Returns:
        Path of the saved PNG.
    """
    targets = np.asarray(targets, dtype=float)
    styles = {"SplitConformal": ("o", "-", "0.25"),
              "NormalizedConformal": ("s", "--", "0.6")}
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for name, vals in achieved.items():
        marker, ls, color = styles.get(name, ("^", "-.", "0.45"))
        ax.plot(
            targets,
            np.asarray(vals, dtype=float),
            marker=marker,
            linestyle=ls,
            color=color,
            linewidth=1.4,
            markersize=5,
            label=name,
        )
    ax.plot([0.45, 1.0], [0.45, 1.0], color="black", linestyle=":", linewidth=1.2,
            label="ideal (y = x)")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Target coverage (1 - alpha)")
    ax.set_ylabel("Achieved coverage on test set")
    ax.set_title("Conformal calibration: target vs achieved coverage")
    ax.legend(fontsize=8, loc="upper left")
    return _save(fig, "fig_coverage.png")


def cost_curve_plot(curve: pd.DataFrame) -> Path:
    """Missed high-risk events (y) against false alarms (x), labelled by threshold.

    Args:
        curve: output of ``src.decision.cost_curve`` (optionally with
            ``total_cost`` from ``expected_cost``; the minimum-cost row
            is circled).

    Returns:
        Path of the saved PNG.
    """
    x = curve["false_alarms"].to_numpy(dtype=float)
    y = curve["missed_high_risk"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, y, color="0.65", linewidth=1.0, zorder=1)
    ax.scatter(x, y, s=26, color="0.25", edgecolors="black", linewidths=0.4, zorder=2)

    # several thresholds often give the exact same predictions, so group
    # identical operating points and label the threshold range once
    grouped = (
        curve.groupby(["false_alarms", "missed_high_risk"], sort=False)[
            "alert_threshold"
        ]
        .agg(["min", "max", "count"])
        .reset_index()
    )
    offsets = [(8, 8), (8, -16), (32, 14), (32, -26), (56, 4), (56, -20)]
    for k, row in grouped.iterrows():
        t0, t1, c = float(row["min"]), float(row["max"]), int(row["count"])
        label = f"{t0:g}" if c == 1 else f"{t0:g} \u2026 {t1:g}"
        ax.annotate(
            label,
            (row["false_alarms"], row["missed_high_risk"]),
            textcoords="offset points",
            xytext=offsets[k % len(offsets)],
            fontsize=7,
            color="0.15",
            arrowprops=dict(
                arrowstyle="-",
                color="0.6",
                linewidth=0.5,
                shrinkA=1,
                shrinkB=3,
            ),
        )
    if "total_cost" in curve.columns:
        best = curve.loc[curve["total_cost"].idxmin()]
        ax.scatter(
            [best["false_alarms"]],
            [best["missed_high_risk"]],
            s=150,
            facecolors="none",
            edgecolors="black",
            linewidths=1.6,
            zorder=3,
            label=f"lowest expected cost (threshold {best['alert_threshold']:g})",
        )
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("False alarms (test set)")
    ax.set_ylabel("Missed high-risk events (test set)")
    ax.set_title("Cost curve: missed threats vs false alarms")
    ax.legend(fontsize=8, loc="best")
    return _save(fig, "fig_cost_curve.png")


def ablation_plot(results: pd.DataFrame, lrp_mean: float) -> Path:
    """Horizontal bars of mean ablation score with std error bars.

    Args:
        results: DataFrame with ``variant`` and ``score_mean`` /
            ``score_std`` columns (rows with a non-finite mean cannot be
            drawn and are annotated instead).
        lrp_mean: mean LRP score across seeds, drawn as a dashed line.

    Returns:
        Path of the saved PNG.
    """
    finite = np.isfinite(results["score_mean"].to_numpy(dtype=float))
    sub = results[finite].copy()
    skipped = results.loc[~finite, "variant"].tolist()

    fig, ax = plt.subplots(figsize=(7.5, 0.7 * len(results) + 2.4))
    y = np.arange(len(sub))
    std = np.nan_to_num(sub["score_std"].to_numpy(dtype=float), nan=0.0)
    ax.barh(
        y,
        sub["score_mean"],
        xerr=std,
        color="0.6",
        edgecolor="black",
        linewidth=0.5,
        error_kw={"linewidth": 0.8, "capsize": 3},
    )
    ax.set_yticks(y)
    ax.set_yticklabels(sub["variant"])
    ax.invert_yaxis()  # variant 1 on top
    if np.isfinite(lrp_mean):
        ax.axvline(
            lrp_mean,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label=f"LRP baseline ({lrp_mean:.3f})",
        )
    span = (
        float(np.nanmax(sub["score_mean"].to_numpy(dtype=float) + std))
        if len(sub)
        else 1.0
    )
    for yi, v in zip(y, sub["score_mean"].to_numpy(dtype=float)):
        ax.text(v + span * 0.012, yi, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0.0, span * 1.12)
    ax.set_xlabel("Challenge score on test set (mean over seeds, lower is better)")
    ax.set_title("Ablation study: contribution of each model component")
    ax.legend(fontsize=8, loc="lower right")
    if skipped:
        ax.text(
            0.99,
            0.02,
            "not drawn (non-finite): " + ", ".join(skipped),
            transform=ax.transAxes,
            ha="right",
            fontsize=7,
            color="0.3",
        )
    return _save(fig, "fig_ablation.png")


def feature_importance_plot(
    names: Sequence[str],
    importances: np.ndarray,
    stds: np.ndarray | None = None,
    top_n: int = 15,
    scoring: str = "ROC-AUC",
) -> Path:
    """Top-``top_n`` permutation importances of the classifier, with error bars.

    Args:
        names: feature names (same order as ``importances``).
        importances: mean importance per feature.
        stds: standard deviation over repeats (optional).
        top_n: how many features to show.
        scoring: the scoring function used, for the axis label.

    Returns:
        Path of the saved PNG.
    """
    names = np.asarray(names, dtype=object)
    imp = np.asarray(importances, dtype=float)
    err = np.zeros_like(imp) if stds is None else np.asarray(stds, dtype=float)
    if not (len(names) == imp.size == err.size):
        raise ValueError("names, importances and stds must have equal length")
    top = np.argsort(imp)[::-1][:top_n][::-1]  # ascending -> best on top

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(
        names[top].astype(str),
        imp[top],
        xerr=err[top],
        color="0.6",
        edgecolor="black",
        linewidth=0.5,
        error_kw={"linewidth": 0.8, "capsize": 2},
    )
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel(f"Permutation importance (mean decrease in test {scoring} when shuffled)")
    ax.set_title(f"Feature importance of the high-risk classifier (top {top_n})")
    return _save(fig, "fig_feature_importance.png")
