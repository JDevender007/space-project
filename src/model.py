"""Module 4: hybrid risk model (BUILD_PROMPT Step 6).

The idea: start from the strong latest-risk baseline (LRP) and learn
ONLY the correction.

- ``HybridRiskModel``    -- HistGradientBoosting delta regressor +
  high-risk classifier (the main model).
- ``LightGBMRiskModel``  -- same interface and tuning loop with
  LightGBM estimators (the comparison model).

Both share the training procedure:

1. clip latest risk and target at FLOOR (-10); delta = clip(target) -
   clip(latest risk);
2. regress delta with a gradient-boosting regressor;
3. classify is_high_risk (target >= -6) with a classifier;
4. out-of-fold (OOF) predictions via StratifiedKFold;
5. tune shrinkage w and the decision mode on the OOF predictions to
   minimise the official challenge_score -- the grid always contains
   w=0 + mode "point", which is exactly LRP, so the tuned model can
   never be worse than LRP on OOF data;
6. store w, mode, threshold, oof_score, oof_lrp_score, oof_residuals
   (clipped target minus the OOF point -- consumed by Module 5) and
   feature_names;
7. refit both estimators on all training data.

Final predictions live on the canonical challenge scale: every value is
either CLIP_LOW (-6.001, "not high risk") or >= HIGH_RISK (-6.0).
"""

from __future__ import annotations

import logging
from typing import ClassVar

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import StratifiedKFold

from src.config import CLIP_LOW, FLOOR, HIGH_RISK, RANDOM_STATE
from src.metrics import challenge_score

logger = logging.getLogger(__name__)

#: shrinkage grid for the delta correction (w=0 == LRP under mode "point")
W_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

#: classifier thresholds for mode "clf": 0.01 .. 0.95 step 0.01
THRESHOLDS: tuple[float, ...] = tuple(round(t, 2) for t in np.arange(0.01, 0.96, 0.01))


def _positive_class_proba(clf, X: pd.DataFrame) -> np.ndarray:
    """Probability of class 1 from a fitted classifier (NaN-safe)."""
    proba = clf.predict_proba(X)
    classes = np.asarray(clf.classes_)
    idx = np.flatnonzero(classes == 1)
    if idx.size == 0:  # degenerate fit that never saw the positive class
        return np.zeros(len(X), dtype=float)
    return np.asarray(proba[:, idx[0]], dtype=float)


class _HybridBase:
    """Shared fit / tune / predict / save machinery (see module docstring)."""

    #: grid of shrinkage values, overridden by subclasses if needed
    w_grid: ClassVar[tuple[float, ...]] = W_GRID
    thresholds: ClassVar[tuple[float, ...]] = THRESHOLDS

    # -- estimator factories, overridden by the concrete models -----------

    def _make_regressor(self):
        raise NotImplementedError

    def _make_classifier(self):
        raise NotImplementedError

    # -- fitted attributes (set in fit) -----------------------------------

    w_: float
    mode_: str                 # "point" or "clf"
    threshold_: float          # NaN when mode_ == "point"
    oof_score_: float
    oof_lrp_score_: float
    oof_residuals_: np.ndarray
    feature_names_: list[str]

    # -- training ---------------------------------------------------------

    def fit(self, X: pd.DataFrame, y) -> "_HybridBase":
        """Tune on out-of-fold predictions, then refit on all data.

        Args:
            X: feature table from ``src.features.build_feature_table``
                (must contain ``last_risk``).
            y: true final risks, one per row of ``X``.

        Returns:
            self (fitted). ``feature_names_`` stores the columns the
            model actually uses: all-NaN columns are dropped at fit
            time (they carry no information and crash sklearn's HGB
            binning) and the same subset is applied at predict time.

        Raises:
            ValueError: if ``y`` has NaN, if fewer than 2 high-risk or
                2 low-risk events (stratified OOF would be invalid), or
                if ``last_risk`` is missing/all-NaN.
            KeyError: if ``X`` lacks ``last_risk``.
        """
        y = np.asarray(y, dtype=float).ravel()
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)} values")
        if np.isnan(y).any():
            raise ValueError("y contains NaN - fit only on labelled events")
        if "last_risk" not in X.columns:
            raise KeyError("X must contain the 'last_risk' column")

        # columns that are entirely NaN carry no information and make
        # sklearn's HGB binning crash (LightGBM tolerates them) -- drop
        # them once at fit time and reuse the exact same set at predict
        # time so every model sees an identical schema.
        usable = ~X.isna().all(axis=0)
        if not usable["last_risk"]:
            raise ValueError("'last_risk' is NaN for every event")
        if not usable.any():
            raise ValueError("every feature column is all-NaN - nothing to fit")
        self.feature_names_ = [c for c in X.columns if usable[c]]
        X = X.loc[:, self.feature_names_]

        latest = np.maximum(X["last_risk"].to_numpy(dtype=float), FLOOR)
        y_clipped = np.maximum(y, FLOOR)
        delta = y_clipped - latest
        is_hr = (y >= HIGH_RISK).astype(int)
        n_pos, n_neg = int(is_hr.sum()), int((1 - is_hr).sum())
        if n_pos < 2 or n_neg < 2:
            raise ValueError(
                f"need >= 2 high-risk and >= 2 low-risk events for "
                f"stratified OOF, got {n_pos} / {n_neg}"
            )

        # 4. out-of-fold predictions for both estimators
        n_splits = int(min(5, n_pos, n_neg))
        skf = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
        )
        delta_oof = np.full(len(X), np.nan, dtype=float)
        p_oof = np.full(len(X), np.nan, dtype=float)
        for train_idx, val_idx in skf.split(X, is_hr):
            reg = self._make_regressor()
            reg.fit(X.iloc[train_idx], delta[train_idx])
            delta_oof[val_idx] = reg.predict(X.iloc[val_idx])

            clf = self._make_classifier()
            clf.fit(X.iloc[train_idx], is_hr[train_idx])
            p_oof[val_idx] = _positive_class_proba(clf, X.iloc[val_idx])

        # 5. tune (w, mode, threshold) on the OOF predictions
        self._tune(y, latest, delta_oof, p_oof)

        # point of the chosen w on the OOF scale (Module 5 consumes this)
        point_oof = latest + self.w_ * delta_oof
        self.oof_residuals_ = y_clipped - point_oof

        # 7. refit both estimators on ALL training data
        self.regressor_ = self._make_regressor()
        self.regressor_.fit(X, delta)
        self.classifier_ = self._make_classifier()
        self.classifier_.fit(X, is_hr)

        logger.info(
            "hybrid fit: w=%s mode=%s threshold=%s oof_score=%.6f "
            "oof_lrp=%.6f (n=%d)",
            self.w_, self.mode_, self.threshold_, self.oof_score_,
            self.oof_lrp_score_, len(X),
        )
        return self

    def _tune(
        self,
        y: np.ndarray,
        latest: np.ndarray,
        delta_oof: np.ndarray,
        p_oof: np.ndarray,
    ) -> None:
        """Grid-search w / mode / threshold minimising challenge_score."""

        def _finals(point: np.ndarray, high: np.ndarray) -> np.ndarray:
            # high  -> max(point, -6);  not high -> -6.001
            return np.where(high, np.maximum(point, HIGH_RISK), CLIP_LOW)

        best_score = float("inf")
        best = (0.0, "point", float("nan"))  # w=0/point == LRP fallback
        lrp_score = float("inf")

        for w in self.w_grid:
            point = latest + w * delta_oof

            # mode "point": high risk iff point >= -6  (w=0 == LRP exactly)
            high = point >= HIGH_RISK
            score = challenge_score(y, _finals(point, high))["score"]
            if w == 0.0:
                lrp_score = score
            if score < best_score:
                best_score, best = score, (w, "point", float("nan"))

            # mode "clf": high risk iff P(high) >= threshold
            for thr in self.thresholds:
                score = challenge_score(y, _finals(point, p_oof >= thr))["score"]
                if score < best_score:
                    best_score, best = score, (w, "clf", float(thr))

        self.w_, self.mode_, self.threshold_ = best
        self.oof_score_ = float(best_score)
        self.oof_lrp_score_ = float(lrp_score)

    # -- inference --------------------------------------------------------

    def predict_details(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-event predictions.

        Args:
            X: feature table with the same columns used in ``fit``
                (extra columns are ignored; the stored
                ``feature_names_`` subset is applied).

        Returns:
            DataFrame with columns ``latest_risk`` (clip(last_risk) at
            FLOOR, the scale the model works on), ``point`` (latest +
            w * predicted delta), ``p_high_risk`` (classifier
            probability) and ``final`` (canonical challenge scale:
            either -6.001 or >= -6).
        """
        self._check_fitted()
        X = X.loc[:, self.feature_names_]
        latest = np.maximum(X["last_risk"].to_numpy(dtype=float), FLOOR)
        delta_pred = self.regressor_.predict(X)
        point = latest + self.w_ * delta_pred
        p_high = _positive_class_proba(self.classifier_, X)

        if self.mode_ == "clf":
            high = p_high >= self.threshold_
        else:
            high = point >= HIGH_RISK
        final = np.where(high, np.maximum(point, HIGH_RISK), CLIP_LOW)

        return pd.DataFrame(
            {
                "latest_risk": latest,
                "point": point,
                "p_high_risk": p_high,
                "final": final,
            }
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Canonical final predictions (one per row of ``X``)."""
        return self.predict_details(X)["final"].to_numpy(dtype=float)

    # -- persistence ------------------------------------------------------

    def save(self, path) -> str:
        """Persist the fitted model with joblib; returns the path used."""
        self._check_fitted()
        joblib.dump(self, path)
        return str(path)

    @classmethod
    def load(cls, path) -> "_HybridBase":
        """Load a model saved with :meth:`save`."""
        return joblib.load(path)

    # -- helpers ----------------------------------------------------------

    def _check_fitted(self) -> None:
        if not hasattr(self, "regressor_"):
            raise RuntimeError(f"{type(self).__name__} is not fitted yet")


class HybridRiskModel(_HybridBase):
    """Main model: HistGradientBoosting delta regressor + classifier."""

    def _make_regressor(self):
        return HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )

    def _make_classifier(self):
        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )


class LightGBMRiskModel(_HybridBase):
    """Comparison model: LightGBM estimators, same interface and tuning."""

    def _make_regressor(self):
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=RANDOM_STATE,
            verbose=-1,
        )

    def _make_classifier(self):
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
