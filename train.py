"""Run Modules 1-6 end to end (BUILD_PROMPT Step 9).

Usage:
    python train.py --synthetic
    python train.py --train "data/Collision Avoidance Challenge - Dataset/kelvins_competition_data/train_data.csv"

Test set: an explicitly labelled ``--test`` file is used as-is (the
official Kelvins test pair, test_data.csv + test_data_private.csv, is
merged automatically and ``true_risk`` becomes ``risk``); otherwise the
train data is split with ``event_split`` (TEST_SIZE, stratified by
event_id -- no leakage). Test events overlapping the training file are
rejected by CDM fingerprint, since ``event_id`` is only unique within
one file.

Outputs (under ``--out``, default ``outputs/``):
    results.csv, predictions.csv, cost_curve.csv, run_info.json,
    model.joblib, and the six fig_*.png paper figures (outputs/figures/).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import src.plots as plots  # noqa: E402
from src.baselines import (  # noqa: E402
    constant_prediction,
    latest_risk_prediction,
    mean_history_prediction,
)
from src.config import (  # noqa: E402
    DATA_DIR,
    FINAL_MAX_TCA,
    FLOOR,
    HIGH_RISK,
    OUTPUT_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data import (  # noqa: E402
    build_events,
    event_fingerprint,
    event_split,
    load_cdms,
    load_test_cdms,
    make_synthetic_cdms,
)
from src.decision import cost_curve, expected_cost, recommend  # noqa: E402
from src.features import build_feature_table  # noqa: E402
from src.metrics import challenge_score, interval_coverage  # noqa: E402
from src.model import HybridRiskModel, LightGBMRiskModel  # noqa: E402
from src.uncertainty import (  # noqa: E402
    NormalizedConformal,
    QuantileBand,
    SplitConformal,
    difficulty_scale,
)

RAW = DATA_DIR / "Collision Avoidance Challenge - Dataset" / "kelvins_competition_data"

RESULT_COLS = [
    "model",
    "score",
    "mse_hr",
    "f2",
    "recall_hr",
    "precision_hr",
    "n_true_hr",
    "coverage",
    "mean_width",
]

#: official numbers from the Kelvins publication - a DIFFERENT test set,
#: kept only as clearly-labelled reference rows (never compared directly)
PUBLISHED_ROWS = [
    {
        "model": "LRP (published, official test set)",
        "score": 0.694,
        "mse_hr": 0.513,
        "f2": 0.739,
        "recall_hr": np.nan,
        "precision_hr": np.nan,
        "n_true_hr": np.nan,
        "coverage": np.nan,
        "mean_width": np.nan,
    },
    {
        "model": "winner (published, official test set)",
        "score": 0.556,
        "mse_hr": 0.407,
        "f2": 0.733,
        "recall_hr": np.nan,
        "precision_hr": np.nan,
        "n_true_hr": np.nan,
        "coverage": np.nan,
        "mean_width": np.nan,
    },
]

#: target coverages for the calibration figure
COVERAGE_TARGETS = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95])


def _git_hash() -> str:
    """Current commit hash, or ``"unknown"`` outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # noqa: BLE001 - git may be absent entirely
        pass
    return "unknown"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate the full pipeline.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--train", type=Path, help="path to a labelled CDM csv")
    src.add_argument("--synthetic", action="store_true", help="use synthetic data")
    p.add_argument("--test", type=Path, default=None,
                   help="optional labelled test csv (the official test pair is "
                        "merged automatically); without it the train data is "
                        "split by event")
    p.add_argument("--out", type=Path, default=OUTPUT_DIR,
                   help="output directory (default: outputs)")
    p.add_argument("--seed", type=int, default=RANDOM_STATE,
                   help=f"random seed (default: {RANDOM_STATE})")
    args = p.parse_args(argv)
    if args.test is not None and args.synthetic:
        p.error("--test only makes sense together with --train")
    return args


def _score_row(name: str, y_true: np.ndarray, pred: np.ndarray) -> dict:
    s = challenge_score(y_true, pred)
    return {
        "model": name,
        "score": s["score"],
        "mse_hr": s["mse_hr"],
        "f2": s["f2"],
        "recall_hr": s["recall_hr"],
        "precision_hr": s["precision_hr"],
        "n_true_hr": s["n_true_hr"],
        "coverage": np.nan,
        "mean_width": np.nan,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() != OUTPUT_DIR.resolve():
        plots.FIG_DIR = out / "figures"  # keep figures inside --out

    # ------------------------------------------------------------------ #
    # 1. events and features (train always; test from file or split)
    # ------------------------------------------------------------------ #
    if args.synthetic:
        cdms = make_synthetic_cdms(seed=args.seed)
        source = "synthetic"
    else:
        cdms = load_cdms(args.train)
        source = str(args.train)
    train_events = build_events(cdms)

    test_events: list[dict] | None = None
    split_mode = "event_split"
    if args.test is not None:
        labelled = build_events(load_test_cdms(args.test), require_target=True)
        if not labelled:
            raise SystemExit(
                f"--test {args.test}: no labelled events (every event needs a "
                f"CDM with time_to_tca < {FINAL_MAX_TCA:g} days). Drop --test "
                "to use event_split on the training file instead."
            )
        train_prints = {event_fingerprint(e) for e in train_events}
        overlapping = [
            e["event_id"] for e in labelled if event_fingerprint(e) in train_prints
        ]
        if overlapping:
            msg = (
                f"--test {args.test}: {len(overlapping)} of {len(labelled)} "
                "test event(s) also appear in the training file (matched by "
                "CDM content, since event_id is file-local; the official "
                "test pair shares a few such events with train). "
                f"Example ids: {overlapping[:5]}"
            )
            if len(overlapping) == len(labelled):
                raise SystemExit(
                    msg + " Refusing: the test file contains only training events."
                )
            print(f"warning: {msg}")
        test_events = labelled
        split_mode = f"labelled file: {args.test}"
    if test_events is None:
        train_events, test_events = event_split(
            train_events, test_size=TEST_SIZE, seed=args.seed
        )

    # one combined feature table -> identical schema on both sides
    all_events = list(train_events) + list(test_events)
    X, y, ids = build_feature_table(all_events)
    n_train = len(train_events)
    X_train, y_train = X.iloc[:n_train], y[:n_train]
    X_test, y_test = X.iloc[n_train:], y[n_train:]
    ids_test = ids[n_train:]
    print(f"source: {source}")
    print(f"split : {split_mode}")
    print(f"train: {n_train} events | test: {len(test_events)} events "
          f"({int((y_test >= HIGH_RISK).sum())} high-risk in test)")

    # ------------------------------------------------------------------ #
    # 2. fit on train only
    # ------------------------------------------------------------------ #
    hybrid = HybridRiskModel().fit(X_train, y_train)
    lgbm = LightGBMRiskModel().fit(X_train, y_train)

    residuals = hybrid.oof_residuals_
    scale_train = difficulty_scale(X_train)
    split_c = SplitConformal(alpha=0.10).fit(residuals)
    norm_c = NormalizedConformal(alpha=0.10).fit(residuals, scale_train)
    band = QuantileBand().fit(X_train, y_train)

    # ------------------------------------------------------------------ #
    # 3. results.csv
    # ------------------------------------------------------------------ #
    predictions = {
        "LRP (latest risk)": latest_risk_prediction(X_test),
        "constant": constant_prediction(X_test),
        "mean history": mean_history_prediction(X_test),
        "HybridRiskModel": hybrid.predict(X_test),
        "LightGBMRiskModel": lgbm.predict(X_test),
    }
    rows = [_score_row(name, y_test, pred) for name, pred in predictions.items()]

    details = hybrid.predict_details(X_test)
    point = details["point"].to_numpy(dtype=float)
    lo90, hi90 = split_c.interval(point)
    y_eval = np.maximum(y_test, FLOOR)  # interval scale: clipped at FLOOR
    scale_test = difficulty_scale(X_test)
    intervals = {
        "HybridRiskModel + SplitConformal": split_c.interval(point),
        "HybridRiskModel + NormalizedConformal": norm_c.interval(point, scale_test),
        "QuantileBand": band.interval(X_test),
    }
    for name, (lo, hi) in intervals.items():
        cov = interval_coverage(y_eval, lo, hi)
        rows.append({
            "model": name, "score": np.nan, "mse_hr": np.nan, "f2": np.nan,
            "recall_hr": np.nan, "precision_hr": np.nan, "n_true_hr": np.nan,
            "coverage": cov["coverage"], "mean_width": cov["mean_width"],
        })
    rows.extend(PUBLISHED_ROWS)
    results = pd.DataFrame(rows)[RESULT_COLS]
    results.to_csv(out / "results.csv", index=False)

    # ------------------------------------------------------------------ #
    # 4. predictions.csv
    # ------------------------------------------------------------------ #
    pred_df = pd.DataFrame({
        "event_id": ids_test,
        "true_final_risk": y_test,
        "latest_risk": details["latest_risk"].to_numpy(dtype=float),
        "point": point,
        "p_high_risk": details["p_high_risk"].to_numpy(dtype=float),
        "final": details["final"].to_numpy(dtype=float),
        "lower_90": lo90,
        "upper_90": hi90,
        "action": recommend(hi90),
    })
    pred_df.to_csv(out / "predictions.csv", index=False)

    # ------------------------------------------------------------------ #
    # 5. cost_curve.csv + run_info.json
    # ------------------------------------------------------------------ #
    priced = expected_cost(cost_curve(y_test, hi90))
    priced.to_csv(out / "cost_curve.csv", index=False)

    threshold = hybrid.threshold_
    run_info = {
        "source": source,
        "split": split_mode,
        "w": float(hybrid.w_),
        "mode": hybrid.mode_,
        "threshold": None if np.isnan(threshold) else float(threshold),
        "oof_score": float(hybrid.oof_score_),
        "oof_lrp_score": float(hybrid.oof_lrp_score_),
        "conformal_q": float(split_c.q_),
        "normalized_conformal_q": float(norm_c.q_),
        "alpha": split_c.alpha,
        "n_train": int(n_train),
        "n_test": int(len(test_events)),
        "seed": int(args.seed),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_hash(),
    }
    (out / "run_info.json").write_text(
        json.dumps(run_info, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------ #
    # 6. model bundle
    # ------------------------------------------------------------------ #
    joblib.dump(
        {"model": hybrid, "conformal": split_c, "feature_names": hybrid.feature_names_},
        out / "model.joblib",
    )

    # ------------------------------------------------------------------ #
    # 7. figures
    # ------------------------------------------------------------------ #
    lrp_score = float(
        results.loc[results["model"] == "LRP (latest risk)", "score"].iloc[0]
    )
    plots.results_bar(results, lrp_score)
    plots.pred_vs_true(y_test, predictions["HybridRiskModel"])

    # 8 example test events: the 4 highest true risks + 4 sampled others
    targets = np.asarray(y_test, dtype=float)
    order = np.argsort(targets)[::-1]
    n_high = min(4, len(order))
    high_idx = order[:n_high]
    rest = np.setdiff1d(np.arange(len(targets)), high_idx)
    rng = np.random.default_rng(args.seed)
    n_low = min(4, len(rest), max(8 - n_high, 0))
    low_idx = rng.choice(rest, size=n_low, replace=False) if n_low else np.array([], int)
    cases = []
    for i in list(high_idx) + list(low_idx):
        i = int(i)
        cases.append({
            "inputs": test_events[i]["inputs"],
            "point": point[i],
            "lo": lo90[i],
            "hi": hi90[i],
            "target": targets[i],
            "title": f"{str(ids_test[i])[:18]}\ntrue = {targets[i]:.2f}",
        })
    plots.interval_examples(cases)

    achieved_split, achieved_norm = [], []
    for target_cov in COVERAGE_TARGETS:
        a = 1.0 - target_cov
        s_a = SplitConformal(alpha=a).fit(residuals)
        n_a = NormalizedConformal(alpha=a).fit(residuals, scale_train)
        achieved_split.append(
            interval_coverage(y_eval, *s_a.interval(point))["coverage"]
        )
        achieved_norm.append(
            interval_coverage(y_eval, *n_a.interval(point, scale_test))["coverage"]
        )
    plots.coverage_plot(
        COVERAGE_TARGETS,
        {"SplitConformal": achieved_split, "NormalizedConformal": achieved_norm},
    )
    plots.cost_curve_plot(priced)

    # permutation importance of the classifier on the test set
    from sklearn.inspection import permutation_importance

    y_hr_test = (y_test >= HIGH_RISK).astype(int)
    if np.unique(y_hr_test).size == 2:
        scoring, score_label = "roc_auc", "ROC-AUC"
    else:
        scoring, score_label = "accuracy", "accuracy"
    imp = permutation_importance(
        hybrid.classifier_,
        X_test.loc[:, hybrid.feature_names_],
        y_hr_test,
        n_repeats=10,
        random_state=args.seed,
        scoring=scoring,
    )
    plots.feature_importance_plot(
        hybrid.feature_names_,
        imp.importances_mean,
        imp.importances_std,
        top_n=15,
        scoring=score_label,
    )

    # ------------------------------------------------------------------ #
    # 8. print the results table
    # ------------------------------------------------------------------ #
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n" + results.to_string(index=False))
    print(f"\nwrote {out / 'results.csv'}, predictions.csv, cost_curve.csv, "
          f"run_info.json, model.joblib and 6 figures")


if __name__ == "__main__":
    main()
