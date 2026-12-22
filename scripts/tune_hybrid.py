"""Step 6 verification: fit HybridRiskModel on REAL training events.

Prints the tuned w, mode and threshold, plus the OOF score against the
OOF LRP score (the number to beat on OOF data). Uses the same event
split as every later step.

Run:  python scripts/tune_hybrid.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR, RANDOM_STATE, TEST_SIZE  # noqa: E402
from src.data import build_events, event_split, load_cdms  # noqa: E402
from src.features import build_feature_table  # noqa: E402
from src.model import HybridRiskModel  # noqa: E402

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
    train_pos = np.array([id_to_pos[e["event_id"]] for e in train_events])
    X_train, y_train = X.iloc[train_pos], y[train_pos]
    n_pos = int((y_train >= -6.0).sum())
    print(f"train: {len(train_events)} events ({n_pos} high-risk), "
          f"X.shape = {X_train.shape}")

    model = HybridRiskModel().fit(X_train, y_train)

    print(f"\nchosen w         = {model.w_}")
    print(f"chosen mode      = {model.mode_}")
    print(f"chosen threshold = {model.threshold_}")
    print(f"OOF score        = {model.oof_score_:.6f}")
    print(f"OOF LRP score    = {model.oof_lrp_score_:.6f}")
    print(f"improvement      = "
          f"{model.oof_lrp_score_ - model.oof_score_:.6f} "
          f"({100 * (model.oof_lrp_score_ - model.oof_score_) / max(model.oof_lrp_score_, 1e-12):.1f}%)")
    if model.w_ == 0.0 and model.mode_ == "point":
        print("NOTE: w=0 + mode 'point' == LRP: the learned correction "
              "did not help on OOF data (honest result).")

    out = model.predict_details(X_train)
    print(f"\npredictions on train: {len(out)} events, "
          f"{int((out['final'] >= -6.0).sum())} called high-risk")


if __name__ == "__main__":
    main()
