"""Evaluation metrics (WP4): Uno's C-index, IPCW Brier score, integrated Brier score.

Censoring weights use the Kaplan-Meier estimate of the censoring distribution G from the *training*
data, as in scikit-survival (``concordance_index_ipcw``, ``brier_score``); results agree with
scikit-survival 0.23+ (``tests/test_metrics.py``). Held-out log-likelihood is only comparable between
models with a full likelihood (the Cox partial likelihood is not).
"""
from __future__ import annotations

import numpy as np


def km_curve(time, event):
    """Kaplan-Meier estimate: (unique event times, S at those times)."""
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    ut = np.unique(time[event == 1])
    S, s = [], 1.0
    for u in ut:
        s *= 1.0 - np.sum((time == u) & (event == 1)) / np.sum(time >= u)
        S.append(s)
    return ut, np.asarray(S)


def censoring_km_curve(time, event):
    """Reverse Kaplan-Meier G(t) = P(C > t). At tied times deaths come before censorings, so patients
    who die at u are not at risk of being censored at u (the usual convention, as in scikit-survival)."""
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    ut = np.unique(time[event == 0])
    G, g = [], 1.0
    for u in ut:
        at_risk = np.sum(time >= u) - np.sum((time == u) & (event == 1))
        g *= 1.0 - np.sum((time == u) & (event == 0)) / at_risk
        G.append(g)
    return ut, np.asarray(G)


class CensoringKM:
    """G(t) = P(C > t) by reverse Kaplan-Meier (censoring is the 'event'); a right-continuous step function."""

    def __init__(self, time, event):
        self.t, self.G = censoring_km_curve(time, event)

    def __call__(self, t) -> np.ndarray:
        t = np.asarray(t, float)
        if len(self.t) == 0:                      # nobody censored: G = 1
            return np.ones_like(t)
        idx = np.searchsorted(self.t, t, side="right") - 1
        return np.where(idx >= 0, self.G[np.maximum(idx, 0)], 1.0)


def uno_c(train_time, train_event, test_time, test_event, risk, tau: float, tied_tol: float = 1e-8) -> float:
    """Uno's IPCW C-index truncated at tau (higher risk = earlier death).

    A death at t_i is compared with everybody still at risk after t_i, including patients censored at
    exactly t_i (they are assumed to outlive the death); deaths at the same time are not compared.
    Risks within ``tied_tol`` count 1/2. Weights 1 / G(t_i)^2 with G from the training data.
    """
    G = CensoringKM(train_time, train_event)
    t = np.asarray(test_time, float)
    d = np.asarray(test_event, int)
    r = np.asarray(risk, float)
    g = G(t)
    if np.any((g <= 0) & (d == 1) & (t < tau)):
        raise ValueError("censoring survival is 0 before tau; choose a smaller tau")
    w = np.where((d == 1) & (t < tau), 1.0 / np.where(g > 0, g, 1.0) ** 2, 0.0)
    num = den = 0.0
    for i in np.nonzero(w)[0]:
        comp = (t > t[i]) | ((t == t[i]) & (d == 0))
        rc = r[comp]
        ties = np.abs(rc - r[i]) <= tied_tol
        den += w[i] * comp.sum()
        num += w[i] * (((r[i] > rc) & ~ties).sum() + 0.5 * ties.sum())
    if den == 0:
        raise ValueError("no comparable pairs before tau")
    return float(num / den)


def brier_score(train_time, train_event, test_time, test_event, surv_at_t, t: float) -> float:
    """IPCW Brier score at time t (Graf et al. 1999); ``surv_at_t`` = predicted S(t | x) per test patient."""
    G = CensoringKM(train_time, train_event)
    tt = np.asarray(test_time, float)
    d = np.asarray(test_event, int)
    S = np.asarray(surv_at_t, float)
    g_i = G(tt)
    g_t = float(G(np.array([t]))[0])
    died = (tt <= t) & (d == 1)
    alive = tt > t
    term = np.zeros(len(tt))
    term[died] = S[died] ** 2 / g_i[died]
    term[alive] = (1.0 - S[alive]) ** 2 / g_t
    return float(term.mean())


def integrated_brier_score(train_time, train_event, test_time, test_event, surv, times) -> float:
    """Integrated Brier score over ``times`` (trapezoid rule, divided by the time span).

    surv : (N_test, len(times)) predicted survival probabilities.
    """
    times = np.asarray(times, float)
    bs = np.array([brier_score(train_time, train_event, test_time, test_event, surv[:, j], t)
                   for j, t in enumerate(times)])
    area = np.sum(np.diff(times) * (bs[1:] + bs[:-1]) / 2.0)
    return float(area / (times[-1] - times[0]))
