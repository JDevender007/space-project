"""Step 4 verification: build the feature table on the REAL training events.

Prints shapes, NaN rates and a sanity check that no feature is constant.
Run:  python scripts/build_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR, RANDOM_STATE, TEST_SIZE  # noqa: E402
from src.data import build_events, event_split, load_cdms  # noqa: E402
from src.features import FEATURE_COLUMNS, build_feature_table  # noqa: E402

RAW = DATA_DIR / "Collision Avoidance Challenge - Dataset" / "kelvins_competition_data"


def main() -> None:
    print(f"loading {RAW / 'train_data.csv'} ...")
    cdms = load_cdms(RAW / "train_data.csv")
    print(f"  {len(cdms):,} CDMs")

    events = build_events(cdms)
    print(f"  {len(events):,} labelled events (input rule applied)")

    X, y, ids = build_feature_table(events)
    print(f"\nX.shape = {X.shape}   (expected ({len(events)}, {len(FEATURE_COLUMNS)}))")
    assert list(X.columns) == list(FEATURE_COLUMNS), "column order drifted"
    assert X.shape == (len(events), len(FEATURE_COLUMNS))

    nan_rate = X.isna().mean().sort_values(ascending=False)
    print("\nNaN rate, top 10:")
    for col, rate in nan_rate.head(10).items():
        print(f"  {col:<28} {rate:6.1%}")

    n_const = int((X.nunique(dropna=False) <= 1).sum())
    print(f"\nconstant columns: {n_const}")

    # split once, exactly as Step 5 will
    tr, te = event_split(events, test_size=TEST_SIZE, seed=RANDOM_STATE)
    print(f"split: {len(tr)} train / {len(te)} test events")
    print(f"high-risk: train {sum(e['target'] >= -6.0 for e in tr)}, "
          f"test {sum(e['target'] >= -6.0 for e in te)}")

    print("\nOK - feature table builds cleanly on real data.")


if __name__ == "__main__":
    main()
