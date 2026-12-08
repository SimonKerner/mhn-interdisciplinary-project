"""Comparison models of the model ladder (WP4).

KM (no covariates) -> Cox with clinical covariates (B1) -> Cox with clinical covariates + genotype,
penalized (B2) -> parametric PH = sMHN at kappa = 0 (B3, ``fit.fit_survival(..., kappa=0)``) ->
two-stage sMHN (B4) -> joint sMHN. Every model returns survival probabilities at given horizons so
that all are scored on the same folds with the same metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import km_curve


class KaplanMeier:
    """Marginal survival, the same prediction for everybody."""

    def fit(self, time, event):
        self.t, self.S = km_curve(time, event)
        return self

    def predict_survival(self, n: int, times) -> np.ndarray:
        times = np.atleast_1d(np.asarray(times, float))
        idx = np.searchsorted(self.t, times, side="right") - 1
        s = np.where(idx >= 0, self.S[np.maximum(idx, 0)], 1.0)
        return np.tile(s, (n, 1))


class CoxModel:
    """Cox proportional hazards (lifelines), optionally penalized (elastic net) and stratified.

    Strata are passed as a column name; the baseline hazard is then stratum-specific, matching the
    stage-stratified baseline of the sMHN.
    """

    def __init__(self, penalizer: float = 0.0, l1_ratio: float = 0.0, strata: str | None = None):
        self.penalizer, self.l1_ratio, self.strata = penalizer, l1_ratio, strata

    def fit(self, df: pd.DataFrame, duration_col: str = "time", event_col: str = "event"):
        from lifelines import CoxPHFitter

        self.columns = [c for c in df.columns if c not in (duration_col, event_col)]
        self.model = CoxPHFitter(penalizer=self.penalizer, l1_ratio=self.l1_ratio)
        self.model.fit(df[self.columns + [duration_col, event_col]], duration_col, event_col,
                       strata=[self.strata] if self.strata else None)
        return self

    def predict_survival(self, df: pd.DataFrame, times) -> np.ndarray:
        times = np.atleast_1d(np.asarray(times, float))
        sf = self.model.predict_survival_function(df[self.columns], times=times)
        return sf.to_numpy().T

    def predict_risk(self, df: pd.DataFrame) -> np.ndarray:
        """Partial hazard (stratum-free risk score)."""
        return np.asarray(self.model.predict_partial_hazard(df[self.columns])).reshape(-1)
