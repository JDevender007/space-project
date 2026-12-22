"""Step 7 verification: interval coverage of all three methods on REAL data.

SplitConformal and NormalizedConformal are fitted on the hybrid model's
out-of-fold residuals (honest); QuantileBand is fitted on the training
events directly. Coverage is evaluated on the held-out test events
against the CLIPPED target (FLOOR = -10), as the spec requires.

Run:  python scripts/coverage.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR, FLOOR, RANDOM_STATE, TEST_SIZE  # noqa: E402
from src.data import build_events, event_split, load_cdms  # noqa: E402
from src.features import build_feature_table  # noqa: E402
from src.metrics import interval_coverage  # noqa: E402
from src.model import HybridRiskModel  # noqa: E402
from src.uncertainty import (  # noqa: E402
    NormalizedConformal,
    QuantileBand,
    SplitConformal,
    difficulty_scale,
)

RAW = DATA_DIR / "Collision Avoidance Challenge - Dataset" / "kelvins_competition_data"


def main() -> None:
    print(f"loading {RAW / 'train_data.csv'} ...")
    cdms = load_cdms(RAW / "train_data.csv")
    events = build_events(cdms)
    X, y, ids = build_feature_table(events)

    train_events, test_events = event_split(
        events, test_size=TEST_SIZE, seed=RANDOM_STATE
    )
    id_to_pos = {eid: i for i, eid in enumerate(ids)}
    tr = np.array([id_to_pos[e["event_id"]] for e in train_events])
    te = np.array([id_to_pos[e["event_id"]] for e in test_events])
    X_train, y_train = X.iloc[tr], y[tr]
    X_test, y_test = X.iloc[te], y[te]
    print(f"train {len(tr)} / test {len(te)} events")

    # honest residuals from the hybrid model's OOF predictions
    model = HybridRiskModel().fit(X_train, y_train)
    residuals = model.oof_residuals_
    scale_train = difficulty_scale(X_train)
    print(f"OOF residuals: n={residuals.size}, "
          f"mean={residuals.mean():.4f}, std={residuals.std():.4f}")

    split_c = SplitConformal(alpha=0.10).fit(residuals)
    norm_c = NormalizedConformal(alpha=0.10).fit(residuals, scale_train)
    band = QuantileBand().fit(X_train, y_train)

    # evaluate on the test events, clipped scale
    point_test = model.predict_details(X_test)["point"].to_numpy()
    scale_test = difficulty_scale(X_test)
    y_eval = np.maximum(y_test, FLOOR)

    methods = {
        "SplitConformal": split_c.interval(point_test),
        "NormalizedConformal": norm_c.interval(point_test, scale_test),
        "QuantileBand": band.interval(X_test),
    }

    print(f"\n{'method':<22} {'coverage':>9} {'mean_width':>11}")
    print("-" * 44)
    for name, (lo, hi) in methods.items():
        out = interval_coverage(y_eval, lo, hi)
        print(f"{name:<22} {out['coverage']:>9.4f} {out['mean_width']:>11.4f}")

    sc = methods["SplitConformal"]
    cov = interval_coverage(y_eval, *sc)["coverage"]
    print(f"\nSplitConformal coverage = {cov:.4f} "
          f"(target 0.90, alpha=0.10)")
    print(f"q (SplitConformal)      = {split_c.q_:.4f}")
    print(f"q (NormalizedConformal) = {norm_c.q_:.4f}")


if __name__ == "__main__":
    main()
