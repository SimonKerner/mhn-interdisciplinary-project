"""Exact simulation of cohorts from the sMHN (WP3, experiment design).

Genotypes at diagnosis are drawn from the network's distribution at observation (cMHN or oMHN). After
diagnosis every patient follows the continuous-time Markov chain exactly (Gillespie, vectorized over
patients): progression at rate kappa * lambda_i(x), death at rate Z_k * b_{s_k}(t) exp(gamma^T z_k) mu(x),
with a piecewise-constant baseline (memoryless restart at every cut) and an optional gamma frailty Z_k
(mean 1, variance ``frailty_var``) for misspecification scenarios. Censoring times are given or drawn.
"""
from __future__ import annotations

import numpy as np

from .crosssection import state_distribution
from .generator import mhn_rates, state_bits
from .survival import Baseline, SurvivalParams


def sample_genotypes(log_theta_full, N: int, rng: np.random.Generator) -> np.ndarray:
    """N genotypes (N x n) from P(x at observation) of a cMHN (n x n) or oMHN ((n+1) x n)."""
    p = np.clip(np.asarray(state_distribution(log_theta_full)), 0.0, None)
    p = p / p.sum()
    n = np.asarray(log_theta_full).shape[1]
    s = rng.choice(len(p), size=N, p=p)
    return state_bits(n)[s].astype(np.int8)


def simulate_survival(X, theta, params: SurvivalParams, baseline: Baseline, rng: np.random.Generator, *,
                      Z=None, stratum=None, censor_times=None, horizon: float = np.inf,
                      frailty_var: float = 0.0):
    """Simulate follow-up after diagnosis.

    Returns (time, event, X_end): observed time (years), 1 = death / 0 = censored, and the genotype at the
    end of follow-up. Censoring is min(censor_times, horizon); with neither, every patient is followed
    until death.
    """
    X = np.asarray(X)
    N, n = X.shape
    Z = np.zeros((N, 0)) if Z is None else np.asarray(Z, dtype=float).reshape(N, -1)
    stratum = np.zeros(N, dtype=int) if stratum is None else np.asarray(stratum, dtype=int)
    C = np.full(N, float(horizon)) if censor_times is None else np.minimum(np.asarray(censor_times, float), horizon)
    lam = np.asarray(mhn_rates(np.asarray(theta, dtype=float)))
    mu = np.exp(params.alpha + state_bits(n) @ params.beta)
    cvec = np.exp(Z @ params.gamma)
    b = np.exp(params.log_baseline)
    frail = rng.gamma(1.0 / frailty_var, frailty_var, N) if frailty_var > 0 else np.ones(N)
    cuts = np.r_[np.asarray(baseline.cuts), np.inf]
    s = (X.astype(np.int64) @ (1 << np.arange(n))).astype(np.int64)
    t = np.zeros(N)
    T = C.copy()
    D = np.zeros(N, dtype=int)
    act = C > 0
    while act.any():
        i = np.where(act)[0]
        m = np.searchsorted(cuts, t[i], side="right") - 1          # current piece [c_m, c_m+1)
        dr = frail[i] * b[stratum[i], m] * cvec[i] * mu[s[i]]
        pr = params.kappa * lam[s[i]]
        R = pr.sum(axis=1) + dr
        tn = t[i] + rng.exponential(1.0 / R)
        end = np.minimum(cuts[m + 1], C[i])
        cross = tn >= end
        cen = cross & (C[i] <= cuts[m + 1])
        T[i[cen]] = C[i[cen]]
        act[i[cen]] = False
        nxt = cross & ~cen                                          # next baseline piece (memoryless)
        t[i[nxt]] = cuts[m[nxt] + 1]
        j = ~cross
        jj = i[j]
        if len(jj) == 0:
            continue
        probs = np.column_stack([pr[j], dr[j]])
        cum = np.cumsum(probs, axis=1) / probs.sum(axis=1, keepdims=True)
        ev = (rng.random(len(jj))[:, None] > cum).sum(axis=1)
        dead = ev == n
        T[jj[dead]] = tn[j][dead]
        D[jj[dead]] = 1
        act[jj[dead]] = False
        alive = jj[~dead]
        s[alive] |= (1 << ev[~dead])
        t[alive] = tn[j][~dead]
    X_end = state_bits(n)[s].astype(np.int8)
    return T, D, X_end


def reverse_km_sampler(time, event):
    """Sampler for censoring times from the reverse Kaplan-Meier of a cohort (censoring = 'event').

    Draws beyond the last censoring time are set to the largest observed time (administrative end).
    """
    from .metrics import censoring_km_curve

    time = np.asarray(time, float)
    ut, G = censoring_km_curve(time, event)
    tmax = float(time.max())

    def draw(m: int, rng: np.random.Generator) -> np.ndarray:
        u = rng.random(m)
        idx = np.searchsorted(-G, -u, side="left")                 # first time with G <= u
        return np.where(idx < len(ut), ut[np.minimum(idx, len(ut) - 1)], tmax)

    return draw
