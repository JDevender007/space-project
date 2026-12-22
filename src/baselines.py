"""Module 3: baselines (AGENTS.md section 3).

Three reference predictors, all emitting the challenge's canonical form:
a risk >= HIGH_RISK (-6.0) keeps its value, anything below becomes
CLIP_LOW (-6.001) -- just under the threshold, so the high-risk call is
"no" and the exact low value never matters (MSE_HR scores only true
high-risk events).

- ``latest_risk_prediction(X)`` -- the LRP baseline, ALWAYS reported
  (AGENTS.md rule 4).
- ``constant_prediction(X)``    -- CLIP_LOW for every event.
- ``mean_history_prediction(X)``-- risk_mean, clipped the same way.

Each takes the feature table from ``src.features.build_feature_table``
and returns a 1-D float array of predictions, ready for
``src.metrics.challenge_score``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CLIP_LOW, HIGH_RISK


def _clip_low(values: np.ndarray) -> np.ndarray:
    """Keep values >= HIGH_RISK, replace everything else with CLIP_LOW."""
    values = np.asarray(values, dtype=float)
    return np.where(values >= HIGH_RISK, values, CLIP_LOW)


def latest_risk_prediction(X: pd.DataFrame) -> np.ndarray:
    """LRP baseline: the last input CDM's risk, clipped per the rules.

    Args:
        X: feature table with a ``last_risk`` column.

    Returns:
        1-D float array, one prediction per event.
    """
    return _clip_low(X["last_risk"].to_numpy(dtype=float))


def constant_prediction(X: pd.DataFrame) -> np.ndarray:
    """Constant baseline: every event predicted just below threshold.

    Args:
        X: feature table (only its length is used).

    Returns:
        1-D float array of CLIP_LOW values.
    """
    return np.full(len(X), CLIP_LOW, dtype=float)


def mean_history_prediction(X: pd.DataFrame) -> np.ndarray:
    """History baseline: mean input risk, clipped per the rules.

    Args:
        X: feature table with a ``risk_mean`` column.

    Returns:
        1-D float array, one prediction per event.
    """
    return _clip_low(X["risk_mean"].to_numpy(dtype=float))
