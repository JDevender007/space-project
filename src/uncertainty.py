"""Module 5: uncertainty quantification (BUILD_PROMPT Step 7).

Three ways to put an interval around a point prediction:

- ``SplitConformal``       -- symmetric interval from a conformity
  quantile of |residuals|. Fit on ``HybridRiskModel.oof_residuals``
  (out-of-fold, so the coverage claim is honest). Distribution-free
  marginal coverage ``1 - alpha`` under exchangeability.
- ``NormalizedConformal``  -- the same quantile, but each residual is
  first divided by a per-event difficulty estimate
  ``s = 0.1 + |risk_last_jump| + risk_std`` (:func:`difficulty_scale`),
  so hard events get wider intervals.
- ``QuantileBand``         -- two HistGradientBoosting quantile
  regressors (low / high) on the clipped target; no coverage
  guarantee, but adapts heteroscedasticity directly.

All intervals live on the clipped scale (FLOOR = -10): evaluate them
against ``np.maximum(y, FLOOR)``, never against the raw target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import FLOOR, RANDOM_STATE

#: per-event difficulty floor so s is never ~0
DIFFICULTY_FLOOR = 0.1


def difficulty_scale(X: pd.DataFrame) -> np.ndarray:
    """Per-event difficulty estimate s = 0.1 + |risk_last_jump| + risk_std.

    ``risk_std`` is undefined for single-CDM events (NaN in the feature
    table) and is treated as 0 there -- those events are not "hard",
    they are merely unobserved.

    Args:
        X: feature table with ``risk_last_jump`` and ``risk_std``.

    Returns:
        1-D float array of strictly positive scales, one per row.
    """
    jump = X["risk_last_jump"].to_numpy(dtype=float)
    std = X["risk_std"].to_numpy(dtype=float)
    std = np.where(np.isnan(std), 0.0, std)
    jump = np.where(np.isnan(jump), 0.0, jump)
    return DIFFICULTY_FLOOR + np.abs(jump) + std


def _conformal_quantile(abs_residuals: np.ndarray, alpha: float) -> float:
    """Conformal quantile: level ``ceil((n+1)(1-alpha))/n``, 'higher'.

    The level is capped at 1.0 for tiny samples (n < 9 at alpha=0.1),
    where the formula would ask for more order statistics than exist;
    capping falls back to the maximum residual, the conservative choice.
    """
    r = np.asarray(abs_residuals, dtype=float).ravel()
    n = r.size
    if n == 0:
        raise ValueError("cannot fit conformal on 0 residuals")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    level = float(np.ceil((n + 1) * (1.0 - alpha)) / n)
    level = min(level, 1.0)
    return float(np.quantile(r, level, method="higher"))


class SplitConformal:
    """Symmetric split conformal interval: ``point +/- q``.

    Fit on honest (out-of-fold) residuals; ``q`` is the conformity
    quantile of |residual| at level ``ceil((n+1)(1-alpha))/n``.
    """

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.q_: float | None = None

    def fit(self, residuals) -> "SplitConformal":
        """Estimate q from |residuals|.

        Args:
            residuals: ``clipped target - point`` (e.g.
                ``HybridRiskModel.oof_residuals_``).

        Returns:
            self.
        """
        self.q_ = _conformal_quantile(np.abs(residuals), self.alpha)
        return self

    def interval(self, point) -> tuple[np.ndarray, np.ndarray]:
        """Symmetric interval around ``point``: ``(point - q, point + q)``."""
        self._check_fitted()
        p = np.asarray(point, dtype=float)
        return p - self.q_, p + self.q_

    def _check_fitted(self) -> None:
        if self.q_ is None:
            raise RuntimeError("SplitConformal is not fitted yet")


class NormalizedConformal:
    """Conformal interval normalized by per-event difficulty.

    Residuals are divided by ``s`` (see :func:`difficulty_scale`) before
    taking the quantile; intervals become ``point +/- q * s``, so
    difficult events (large last jump / high spread) get wider bands.
    """

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.q_: float | None = None

    def fit(self, residuals, scale) -> "NormalizedConformal":
        """Estimate q from ``|residual| / scale``.

        Args:
            residuals: ``clipped target - point`` per event.
            scale: per-event difficulty ``s`` (same length), e.g. from
                :func:`difficulty_scale`.

        Returns:
            self.

        Raises:
            ValueError: if lengths differ or a scale is not positive.
        """
        r = np.abs(np.asarray(residuals, dtype=float).ravel())
        s = np.asarray(scale, dtype=float).ravel()
        if r.shape != s.shape:
            raise ValueError(
                f"residuals and scale must match, got {r.shape[0]} and {s.shape[0]}"
            )
        if np.any(~(s > 0)):
            raise ValueError("scale must be strictly positive")
        self.q_ = _conformal_quantile(r / s, self.alpha)
        return self

    def interval(self, point, scale) -> tuple[np.ndarray, np.ndarray]:
        """Difficulty-scaled interval: ``(point - q*s, point + q*s)``."""
        self._check_fitted()
        p = np.asarray(point, dtype=float)
        s = np.asarray(scale, dtype=float)
        if p.shape != s.shape:
            raise ValueError(
                f"point and scale must match, got {p.shape[0]} and {s.shape[0]}"
            )
        half = self.q_ * s
        return p - half, p + half

    def _check_fitted(self) -> None:
        if self.q_ is None:
            raise RuntimeError("NormalizedConformal is not fitted yet")


class QuantileBand:
    """Asymmetric interval from two gradient-boosting quantile fits.

    Two ``HistGradientBoostingRegressor(loss="quantile")`` models are
    trained on the CLIPPED target (``max(y, FLOOR)``): one at ``low``
    quantile, one at ``high``. The returned band is sorted so that
    ``lo <= hi`` always holds.

    No distribution-free coverage guarantee -- unlike the conformal
    methods, this is a pure regression band.
    """

    def __init__(self, low: float = 0.05, high: float = 0.95):
        if not 0.0 <= low < high <= 1.0:
            raise ValueError(f"need 0 <= low < high <= 1, got {low}, {high}")
        self.low = low
        self.high = high
        self.lo_model_: HistGradientBoostingRegressor | None = None
        self.hi_model_: HistGradientBoostingRegressor | None = None

    @staticmethod
    def _make(quantile: float) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )

    def fit(self, X: pd.DataFrame, y) -> "QuantileBand":
        """Fit both quantile regressors on ``max(y, FLOOR)``.

        Args:
            X: feature table (all-NaN columns dropped, like the models
                in ``src.model``).
            y: true targets (clipped internally at FLOOR).

        Returns:
            self.
        """
        y_clipped = np.maximum(np.asarray(y, dtype=float).ravel(), FLOOR)
        if len(X) != len(y_clipped):
            raise ValueError(
                f"X has {len(X)} rows but y has {y_clipped.shape[0]} values"
            )
        usable = ~X.isna().all(axis=0)
        self.feature_names_ = [c for c in X.columns if usable[c]]
        Xf = X.loc[:, self.feature_names_]

        self.lo_model_ = self._make(self.low)
        self.lo_model_.fit(Xf, y_clipped)
        self.hi_model_ = self._make(self.high)
        self.hi_model_.fit(Xf, y_clipped)
        return self

    def interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predicted ``(lo, hi)`` band, sorted so lo <= hi."""
        if self.lo_model_ is None or self.hi_model_ is None:
            raise RuntimeError("QuantileBand is not fitted yet")
        Xf = X.loc[:, self.feature_names_]
        a = self.lo_model_.predict(Xf)
        b = self.hi_model_.predict(Xf)
        return np.minimum(a, b), np.maximum(a, b)
