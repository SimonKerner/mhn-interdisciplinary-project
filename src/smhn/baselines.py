"""Comparison models of the model ladder (WP4).

KM (no covariates) -> Cox with clinical covariates (B1) -> Cox with clinical covariates + genotype,
penalized (B2) -> parametric PH = sMHN at kappa = 0 (B3, ``fit.fit_survival(..., kappa=0)``) ->
two-stage sMHN (B4) -> joint sMHN. Every model returns survival probabilities at given horizons so
that all are scored on the same folds with the same metrics.

Risk score: for every model the risk used by Uno's C (and the time-dependent AUC) at horizon tau is
1 - S(tau | x, z, stratum), via ``predict_risk(..., tau)``. A partial hazard is not a valid common score:
for a stratified Cox model it drops the stratum baseline (stage, the strongest predictor), and for the
sMHN at kappa > 0 hazards are not proportional, so no single linear predictor ranks patients at every
horizon (review of 9 Dec 2026, findings 3.1-3.2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import km_curve


def risk_at(surv_at_tau) -> np.ndarray:
    """Risk score 1 - S(tau) from predicted survival probabilities at tau."""
    return 1.0 - np.asarray(surv_at_tau, float)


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

    def predict_risk(self, n: int, tau: float) -> np.ndarray:
        return risk_at(self.predict_survival(n, [tau])[:, 0])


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
        """S(t | covariates, stratum): one row per row of ``df`` (in the order of ``df``), one column per time.

        A stratified lifelines model returns its predictions grouped by stratum, not in input order; the
        columns are therefore re-aligned by label (on a fresh 0..n-1 index, so duplicate or non-contiguous
        index labels cannot mix patients up).
        """
        d = df.reset_index(drop=True)
        times = np.atleast_1d(np.asarray(times, float))
        sf = self.model.predict_survival_function(d[self.columns], times=times)
        if sf.shape[1] != len(d) or not set(sf.columns) == set(d.index):
            raise RuntimeError("lifelines returned predictions that cannot be matched to the input rows")
        return sf[d.index].to_numpy().T

    def predict_risk(self, df: pd.DataFrame, tau: float) -> np.ndarray:
        """Risk score at horizon tau: 1 - S(tau | covariates, stratum) (see the module docstring)."""
        return risk_at(self.predict_survival(df, [tau])[:, 0])

    def predict_partial_hazard(self, df: pd.DataFrame) -> np.ndarray:
        """exp(linear predictor). Ignores the stratum of a stratified model; not a risk score for evaluation."""
        d = df.reset_index(drop=True)
        return np.asarray(self.model.predict_partial_hazard(d[self.columns])).reshape(-1)
