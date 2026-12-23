"""Ablation study and error analysis (BUILD_PROMPT Step 10).

Usage:
    python ablation.py [--train PATH | --synthetic] [--out outputs]

Part A -- ablation: seven variants, each fitted with ``HybridRiskModel``
(forced variants use small subclasses) and scored with
``challenge_score`` on the test split, repeated over seeds 0-4; the
split mechanics are train.py's (``event_split``, TEST_SIZE, stratified
by event_id -- no leakage). The feature ablations force w=1: with the
tuned w the model can pick w=0 (== LRP), and then dropping features
cannot change anything. The table records each variant's w, mode and
threshold so the reader can see what was actually fitted. Writes
``outputs/ablation.csv`` (mean, std, per-seed scores and settings) and
``outputs/figures/fig_ablation.png``.

Part B -- error analysis on train.py's split (seed RANDOM_STATE = 42)
with the full model:

- ``outputs/by_group.csv``: score and recall per mission_id and per
  c_object_type (events, high-risk events, score, recall);
- ``outputs/worst_events.csv``: up to 20 true high-risk test events
  with the largest absolute error, with latest_risk, final, true_risk,
  n_cdms, risk_last_jump and c_sigma_t_ratio (the test split has fewer
  than 20 high-risk events, so all of them are listed).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import src.plots as plots  # noqa: E402
from src.baselines import latest_risk_prediction  # noqa: E402
from src.config import (  # noqa: E402
    DATA_DIR,
    FLOOR,
    HIGH_RISK,
    OUTPUT_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data import build_events, event_split, load_cdms, make_synthetic_cdms  # noqa: E402
from src.features import (  # noqa: E402
    HISTORY_COLS,
    TYPE_COLS,
    build_feature_table,
)
from src.metrics import challenge_score  # noqa: E402
from src.model import HybridRiskModel  # noqa: E402

RAW = (
    DATA_DIR
    / "Collision Avoidance Challenge - Dataset"
    / "kelvins_competition_data"
    / "train_data.csv"
)

#: ablation seeds (mean +/- std over these five splits)
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

#: columns carrying space-weather inputs (feature names are last_*-prefixed)
SPACE_WEATHER = {"last_F10", "last_F3M", "last_SSN", "last_AP"}


class RawTargetModel(HybridRiskModel):
    """w forced to 1.0 -- the delta correction is always applied.

    Used for the feature ablations: with the tuned w the model may pick
    w=0 (== LRP), in which case dropping features cannot change anything
    and the ablation measures nothing.  Forcing w=1 keeps the correction
    in the loop so each feature group's contribution is visible.
    """

    w_grid: tuple[float, ...] = (1.0,)


class NoClassifierModel(HybridRiskModel):
    """Ablation 6: mode forced to "point" (no classifier threshold)."""

    thresholds: tuple[float, ...] = ()


def _drop_history(col: str) -> bool:
    return col in HISTORY_COLS


def _drop_covariance(col: str) -> bool:
    return "_sigma_" in col or "_covariance_det" in col


def _drop_space_weather(col: str) -> bool:
    return col in SPACE_WEATHER


#: (name, column-drop predicate, model class; None model = LRP baseline)
VARIANTS: list[tuple[str, "((str) -> bool) | None", "type | None"]] = [
    ("full", None, HybridRiskModel),
    ("raw_target_w1", None, RawTargetModel),
    ("no_history_w1", _drop_history, RawTargetModel),
    ("no_covariance_w1", _drop_covariance, RawTargetModel),
    ("no_space_weather_w1", _drop_space_weather, RawTargetModel),
    ("no_classifier", None, NoClassifierModel),
    ("latest_risk", None, None),  # LRP baseline, no fitting
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ablation + error analysis.")
    p.add_argument("--train", type=Path, default=RAW,
                   help="labelled CDM csv (default: the Step 1 download)")
    p.add_argument("--synthetic", action="store_true",
                   help="use synthetic data instead of --train")
    p.add_argument("--out", type=Path, default=OUTPUT_DIR,
                   help="output directory (default: outputs)")
    return p.parse_args(argv)


def _kept_columns(drop, columns) -> list[str]:
    """Columns after applying the variant's drop predicate (None = keep all)."""
    if drop is None:
        return list(columns)
    return [c for c in columns if not drop(c)]


def run_ablation(
    events: list[dict], out: Path, seed_note: str = ""
) -> pd.DataFrame:
    """Fit every variant on every seed split; return the summary table."""
    X_all, y_all, ids_all = build_feature_table(events)
    positions = pd.Index(np.asarray(ids_all))

    scores: dict[str, list[float]] = {name: [] for name, _, _ in VARIANTS}
    settings: dict[str, dict[str, list]] = {
        name: {"w": [], "mode": [], "threshold": []} for name, _, _ in VARIANTS
    }
    for seed in SEEDS:
        train_ev, test_ev = event_split(events, test_size=TEST_SIZE, seed=seed)
        tr_idx = positions.get_indexer([e["event_id"] for e in train_ev])
        te_idx = positions.get_indexer([e["event_id"] for e in test_ev])
        if (tr_idx < 0).any() or (te_idx < 0).any():
            raise RuntimeError(f"event id missing from feature table (seed {seed})")
        X_tr, y_tr = X_all.iloc[tr_idx], y_all[tr_idx]
        X_te, y_te = X_all.iloc[te_idx], y_all[te_idx]
        print(
            f"seed {seed}: {len(train_ev)} train / {len(test_ev)} test "
            f"({int((y_te >= HIGH_RISK).sum())} high-risk)",
            flush=True,
        )

        for name, drop, model_cls in VARIANTS:
            if model_cls is None:
                pred = latest_risk_prediction(X_te)
                settings[name]["w"].append(float("nan"))
                settings[name]["mode"].append("n/a")
                settings[name]["threshold"].append(float("nan"))
            else:
                cols = _kept_columns(drop, X_tr.columns)
                model = model_cls()
                model.fit(X_tr.loc[:, cols], y_tr)
                pred = model.predict(X_te.loc[:, cols])
                settings[name]["w"].append(float(model.w_))
                settings[name]["mode"].append(str(model.mode_))
                settings[name]["threshold"].append(float(model.threshold_))
            score = challenge_score(y_te, pred)["score"]
            scores[name].append(float(score))
            print(f"    {name:20s} {score:.6f}", flush=True)

    rows = []
    for name, _, _ in VARIANTS:
        arr = np.asarray(scores[name], dtype=float)
        mean = float(np.mean(arr))
        # a non-finite seed (f2 = 0) makes the spread meaningless
        std = float(np.std(arr, ddof=1)) if np.isfinite(arr).all() else np.nan
        row: dict = {"variant": name, "score_mean": mean, "score_std": std}
        row.update({f"seed_{s}": float(v) for s, v in zip(SEEDS, arr)})
        # the tuned settings, unique across seeds (e.g. "0.0" or "0.0,0.25")
        row["w"] = ",".join(
            f"{v:g}" for v in sorted({x for x in settings[name]["w"]
                                     if np.isfinite(x)})
        ) or "n/a"
        row["mode"] = ",".join(sorted(set(settings[name]["mode"])))
        thrs = {x for x in settings[name]["threshold"] if np.isfinite(x)}
        row["threshold"] = ",".join(f"{v:g}" for v in sorted(thrs)) or "n/a"
        rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(out / "ablation.csv", index=False)

    lrp_mean = float(
        results.loc[results["variant"] == "latest_risk", "score_mean"].iloc[0]
    )
    plots.ablation_plot(results, lrp_mean)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"\nablation (mean +/- std over seeds {SEEDS}){seed_note}")
        print(results.to_string(index=False))
    return results


def run_error_analysis(events: list[dict], out: Path) -> None:
    """by_group.csv + worst_events.csv on train.py's split (seed 42)."""
    train_ev, test_ev = event_split(events, test_size=TEST_SIZE,
                                    seed=RANDOM_STATE)
    # identical construction to train.py -> identical model and rows
    all_ev = list(train_ev) + list(test_ev)
    X, y, ids = build_feature_table(all_ev)
    n_train = len(train_ev)
    X_tr, y_tr = X.iloc[:n_train], y[:n_train]
    X_te, y_te, ids_te = X.iloc[n_train:], y[n_train:], ids[n_train:]

    hybrid = HybridRiskModel().fit(X_tr, y_tr)
    pred = hybrid.predict(X_te)
    print(
        f"\nerror analysis: seed {RANDOM_STATE}, {len(X_te)} test events "
        f"({int((y_te >= HIGH_RISK).sum())} high-risk), "
        f"w={hybrid.w_} mode={hybrid.mode_}",
        flush=True,
    )

    # -- by mission_id and c_object_type --------------------------------
    mission = (
        X_te["last_mission_id"].fillna("NA").astype(str)
        if "last_mission_id" in X_te.columns
        else pd.Series("NA", index=X_te.index)
    )
    type_cols = [c for c in TYPE_COLS if c in X_te.columns]
    th = X_te[type_cols]
    is_na = th.isna().all(axis=1)
    is_zero = (th.fillna(0.0) == 0.0).all(axis=1)
    ttype = pd.Series("NA", index=X_te.index, dtype=object)
    known = ~is_na
    ttype.loc[known] = (
        th.loc[known].idxmax(axis=1).str.replace("type_", "", regex=False)
    )
    ttype.loc[known & is_zero] = "OTHER"

    frame = pd.DataFrame(
        {"mission_id": mission, "c_object_type": ttype, "y": y_te, "p": pred}
    )
    group_rows = []
    for group_by in ("mission_id", "c_object_type"):
        for gval, grp in frame.groupby(group_by, sort=True):
            s = challenge_score(grp["y"].to_numpy(), grp["p"].to_numpy())
            group_rows.append(
                {
                    "group_by": group_by,
                    "group": gval,
                    "n_events": int(len(grp)),
                    "n_high_risk": int(s["n_true_hr"]),
                    "score": s["score"],
                    "recall": s["recall_hr"],
                }
            )
    by_group = pd.DataFrame(group_rows)
    by_group.to_csv(out / "by_group.csv", index=False)

    # -- worst true high-risk events by absolute error -------------------
    err = np.abs(pred - y_te)
    high = np.flatnonzero(y_te >= HIGH_RISK)
    order = high[np.argsort(err[high])[::-1]][:20]
    worst = pd.DataFrame(
        {
            "event_id": ids_te[order],
            "latest_risk": np.maximum(
                X_te["last_risk"].to_numpy(dtype=float)[order], FLOOR
            ),
            "final": pred[order],
            "true_risk": y_te[order],
            "n_cdms": X_te["n_cdms"].to_numpy(dtype=float)[order],
            "risk_last_jump": X_te["risk_last_jump"].to_numpy(dtype=float)[order],
            "c_sigma_t_ratio": X_te["c_sigma_t_ratio"].to_numpy(dtype=float)[order],
            "abs_error": err[order],
        }
    )
    worst.to_csv(out / "worst_events.csv", index=False)

    # factual note: do the worst events show larger jumps / uncertainty?
    jump_worst = worst["risk_last_jump"].abs().median()
    jump_test = X_te["risk_last_jump"].abs().median()
    sig_worst = worst["c_sigma_t_ratio"].median()
    sig_test = X_te["c_sigma_t_ratio"].median()
    n_worst = worst["n_cdms"].median()
    n_test = X_te["n_cdms"].median()
    print(
        f"worst_events: {len(worst)} of {len(high)} high-risk test events "
        f"(the split has fewer than 20)\n"
        f"  median |risk_last_jump|: worst {jump_worst:.3f} vs test {jump_test:.3f}\n"
        f"  median c_sigma_t_ratio : worst {sig_worst:.3f} vs test {sig_test:.3f}\n"
        f"  median n_cdms          : worst {n_worst:.1f} vs test {n_test:.1f}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() != OUTPUT_DIR.resolve():
        plots.FIG_DIR = out / "figures"

    if args.synthetic:
        cdms = make_synthetic_cdms(seed=RANDOM_STATE)
        source = "synthetic"
    else:
        cdms = load_cdms(args.train)
        source = str(args.train)
    events = build_events(cdms)
    print(f"source: {source} | labelled events: {len(events)}", flush=True)

    run_ablation(events, out)
    if not args.synthetic:
        run_error_analysis(events, out)
    else:
        print("skipping error analysis on synthetic data", flush=True)

    print(
        f"\nwrote {out / 'ablation.csv'}, fig_ablation.png"
        + ("" if args.synthetic else ", by_group.csv, worst_events.csv")
    )


if __name__ == "__main__":
    main()
