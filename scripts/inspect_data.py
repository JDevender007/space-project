"""Read-only inspection of the Kelvins Collision Avoidance dataset (Step 1).

Reports file names/sizes, per-CSV shape and columns, unique event counts,
whether the test file carries final-risk labels, the distribution of the
risk column, and how many events satisfy the labelling rule
(last CDM with time_to_tca < 1) and how many of those are high risk
(final risk >= -6).

Never modifies any data file.

Usage:
    python scripts/inspect_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow running from the project root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402

REQUIRED_COLUMNS = {"event_id", "time_to_tca", "risk"}


def _human_size(n: int) -> str:
    """Format a byte count as a human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n} GB"


def inspect_csv(path: Path) -> None:
    """Print a full read-only report for one Kelvins CSV."""
    print("=" * 78)
    print(f"FILE: {path.name}  ({_human_size(path.stat().st_size)})")
    print("=" * 78)

    df = pd.read_csv(path)

    n_events = df["event_id"].nunique() if "event_id" in df.columns else 0
    print(f"rows (CDMs) : {len(df):,}")
    print(f"columns     : {df.shape[1]}")
    print(f"events      : {n_events:,}")

    missing_required = REQUIRED_COLUMNS - set(df.columns)
    if missing_required:
        print(f"!! MISSING REQUIRED COLUMNS: {sorted(missing_required)}")
        return

    print(f"\ncolumn list ({df.shape[1]}):")
    print(", ".join(map(str, df.columns)))

    # ---- risk distribution ------------------------------------------------
    risk = df["risk"]
    print("\nrisk column:")
    print(f"  min         : {risk.min():.4f}")
    print(f"  max         : {risk.max():.4f}")
    print(f"  most common : {risk.mode().iloc[0]:.4f} "
          f"(count {int(risk.value_counts().iloc[0]):,})")
    print(f"  % <= -30    : {(risk <= -30).mean() * 100:.2f}%")

    # ---- event-level labelling rule --------------------------------------
    # last CDM = smallest time_to_tca per event
    last_idx = df.groupby("event_id")["time_to_tca"].idxmin()
    last = df.loc[last_idx].copy()
    labelled = last[last["time_to_tca"] < config.FINAL_MAX_TCA]
    high_risk = labelled[labelled["risk"] >= config.HIGH_RISK]

    print("\nevent-level rules (INPUT_MIN_TCA = "
          f"{config.INPUT_MIN_TCA}, FINAL_MAX_TCA = {config.FINAL_MAX_TCA}):")
    print(f"  events with a CDM < {config.FINAL_MAX_TCA} d "
          f"(labelled)          : {len(labelled):,}")
    print(f"  of those, final risk >= {config.HIGH_RISK:g} (high risk) : "
          f"{len(high_risk):,}")
    print(f"  events with >= 1 input CDM (time_to_tca >= "
          f"{config.INPUT_MIN_TCA:g}) : "
          f"{int((df.groupby('event_id')['time_to_tca'].max() >= config.INPUT_MIN_TCA).sum()):,}")

    # ---- test-file label check -------------------------------------------
    has_final_cdm = bool((df["time_to_tca"] < 1).any())
    print(f"\ncontains CDMs with time_to_tca < 1 "
          f"(i.e. final-risk labels present): {has_final_cdm}")


def main() -> None:
    """Inspect every CSV found in data/ (read-only)."""
    data_dir = config.DATA_DIR
    if not data_dir.exists():
        sys.exit(f"data directory not found: {data_dir.resolve()}")

    csvs = sorted(p for p in data_dir.rglob("*.csv"))
    zips = sorted(p for p in data_dir.rglob("*.zip"))

    print(f"data directory: {data_dir.resolve()}")
    for z in zips:
        print(f"  archive: {z.name} ({_human_size(z.stat().st_size)})")
    if not csvs:
        print("  no CSV files found -- unzip the dataset into data/ first")
        return

    for path in csvs:
        inspect_csv(path)
        print()


if __name__ == "__main__":
    main()
