"""Step 5 verification: challenge_score of the three baselines on REAL data.

Event split with TEST_SIZE=0.2 and RANDOM_STATE=42 (the split every
later step must reuse). The LRP number printed here is the number to
beat; it will differ from the published 0.694 because our split differs.

Run:  python scripts/baseline_scores.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import (  # noqa: E402
    constant_prediction,
    latest_risk_prediction,
    mean_history_prediction,
)
from src.config import DATA_DIR, RANDOM_STATE, TEST_SIZE  # noqa: E402
from src.data import build_events, event_split, load_cdms  # noqa: E402
from src.features import build_feature_table  # noqa: E402
from src.metrics import challenge_score  # noqa: E402

RAW = DATA_DIR / "Collision Avoidance Challenge - Dataset" / "kelvins_competition_data"

BASELINES = {
    "LRP (latest risk)": latest_risk_prediction,
    "constant": constant_prediction,
    "mean history": mean_history_prediction,
}


def main() -> None:
    print(f"loading {RAW / 'train_data.csv'} ...")
    cdms = load_cdms(RAW / "train_data.csv")
    events = build_events(cdms)
    X, y, ids = build_feature_table(events)
    print(f"  {len(events):,} labelled events, X.shape = {X.shape}")

    train_events, test_events = event_split(
        events, test_size=TEST_SIZE, seed=RANDOM_STATE
    )
    # index the feature rows by position so train/test slice X consistently
    id_to_pos = {eid: i for i, eid in enumerate(ids)}
    test_pos = np.array([id_to_pos[e["event_id"]] for e in test_events])
    X_test = X.iloc[test_pos]
    y_test = y[test_pos]

    n_true_hr = int((y_test >= -6.0).sum())
    print(f"split: {len(train_events)} train / {len(test_events)} test events "
          f"({n_true_hr} high-risk in test)")
    print(f"{'baseline':<20} {'score':>10} {'mse_hr':>10} {'f2':>7} "
          f"{'recall':>7} {'prec':>7} {'n_true_hr':>9}")
    print("-" * 75)

    results = {}
    for name, fn in BASELINES.items():
        out = challenge_score(y_test, fn(X_test))
        results[name] = out
        score = out["score"]
        score_str = f"{score:.6f}" if score != float("inf") else "inf"
        print(f"{name:<20} {score_str:>10} {out['mse_hr']:>10.6f} "
              f"{out['f2']:>7.4f} {out['recall_hr']:>7.4f} "
              f"{out['precision_hr']:>7.4f} {out['n_true_hr']:>9d}")

    print(f"\nLRP baseline on our split = "
          f"{results['LRP (latest risk)']['score']:.6f}")
    print("(published LRP 0.694 used a different split -- reference only)")


if __name__ == "__main__":
    main()
