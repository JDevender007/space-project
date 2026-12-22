"""All constants and paths for the collision-risk project (Module 0).

Every other module imports from here instead of repeating numbers.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("COLLISION_DATA_DIR", "data"))
OUTPUT_DIR = Path(os.environ.get("COLLISION_OUTPUT_DIR", "outputs"))
FIG_DIR = OUTPUT_DIR / "figures"

# --------------------------------------------------------------------------
# Event construction rules (Kelvins challenge)
# --------------------------------------------------------------------------
INPUT_MIN_TCA = 2.0   # days; inputs must be at least this far out
FINAL_MAX_TCA = 1.0   # days; last CDM must be closer than this

# --------------------------------------------------------------------------
# Risk thresholds (risk is log10 probability)
# --------------------------------------------------------------------------
HIGH_RISK = -6.0      # log10 threshold for the high-risk class
CLIP_LOW = -6.001     # value used for low-risk predictions
FLOOR = -10.0         # risks below this are clipped for training/eval
DATA_FLOOR = -30.0    # values at or below this are stuck at the data floor
                      # (82.5% of final risks; EDA finding 1)

# --------------------------------------------------------------------------
# Modelling / reproducibility
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5
ALPHA = 0.10          # conformal miscoverage level -> 90% intervals

# --------------------------------------------------------------------------
# Decision thresholds (act on the upper bound of the interval)
# --------------------------------------------------------------------------
PLAN_THRESHOLD = -4.0
MONITOR_THRESHOLD = -6.0
