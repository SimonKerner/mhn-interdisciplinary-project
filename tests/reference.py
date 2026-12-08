"""Independent reference implementations for the tests (ported from the project's
``dmhn_reference_checks.py`` and ``bridge_checks.py``): obviously-correct but slow dense code."""
from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla


def state_matrix(n: int) -> np.ndarray:
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.int8)


def build_Q_loops(log_theta: np.ndarray) -> np.ndarray:
    """Q by its definition, one transition at a time."""
    n = log_theta.shape[0]
    X = state_matrix(n)
    N = 2**n
    Q = np.zeros((N, N))
    for s in range(N):
        for i in range(n):
            if X[s, i] == 0:
                rate = math.exp(log_theta[i, i] + X[s] @ log_theta[i])     # x_i = 0: the sum runs over j != i
                Q[s | (1 << i), s] += rate
                Q[s, s] -= rate
    return Q


def build_Q_kron(log_theta: np.ndarray) -> np.ndarray:
    """Q as a sum of n Kronecker products (Schill et al. 2020, eq. 8), event 0 = least significant bit."""
    n = log_theta.shape[0]
    Th = np.exp(log_theta)
    Q = np.zeros((2**n, 2**n))
    for i in range(n):
        factors = []
        for j in range(n):
            if j == i:
                factors.append(np.array([[-Th[i, i], 0.0], [Th[i, i], 0.0]]))
            else:
                factors.append(np.diag([1.0, Th[i, j]]))
        term = np.array([[1.0]])
        for F in reversed(factors):
            term = np.kron(term, F)
        Q += term
    return Q


def mu_vector(alpha: float, beta: np.ndarray) -> np.ndarray:
    return np.exp(alpha + state_matrix(len(beta)) @ beta)


def random_model(n: int, seed: int, scale: float = 0.7):
    rng = np.random.default_rng(seed)
    lt = rng.normal(0, scale, (n, n))
    lt[np.diag_indices(n)] = rng.normal(-0.5, 0.5, n)
    return lt, math.log(0.15), rng.normal(0, 0.8, n)


def exact_loglik_terms(log_theta, params, baseline, X, time, event, Z=None, stratum=None) -> np.ndarray:
    """Per-patient log-likelihood with dense scipy matrix exponentials, piece by piece."""
    X = np.asarray(X)
    N, n = X.shape
    Z = np.zeros((N, 0)) if Z is None else np.asarray(Z, float)
    stratum = np.zeros(N, int) if stratum is None else np.asarray(stratum, int)
    Q = build_Q_loops(np.asarray(log_theta))
    mu0 = mu_vector(params.alpha, params.beta)
    cuts = np.r_[np.asarray(baseline.cuts), np.inf]
    out = np.empty(N)
    for k in range(N):
        v = np.zeros(2**n)
        v[int(X[k] @ (1 << np.arange(n)))] = 1.0
        c = math.exp(Z[k] @ params.gamma)
        for m in range(baseline.n_pieces):
            lo, hi = cuts[m], cuts[m + 1]
            if time[k] <= lo:
                break
            b = math.exp(params.log_baseline[stratum[k], m])
            v = sla.expm((min(time[k], hi) - lo) * (params.kappa * Q - b * c * np.diag(mu0))) @ v
        m_ev = int(baseline.piece(time[k]))
        b_ev = math.exp(params.log_baseline[stratum[k], m_ev])
        out[k] = math.log(b_ev * c * (mu0 @ v)) if event[k] else math.log(v.sum())
    return out


def schill_expanded(log_theta, alpha, beta, kappa, x, t, out_effect=-60.0):
    """Schill's expanded representation (thesis eqs. 6.4-6.9; slides of 28 May 2025): death is MHN event n
    with indicator vector d; F(t) = d^T e^{tQ} p0 and f(t) = d^T Q e^{tQ} p0 on 2^(n+1) states.
    ``out_effect`` is the effect of death on the genomic events (it must not matter)."""
    n = len(beta)
    big = np.zeros((n + 1, n + 1))
    big[:n, :n] = log_theta
    big[np.arange(n), np.arange(n)] += math.log(kappa)          # calendar speed absorbed into the base rates
    big[n, :n] = beta
    big[n, n] = alpha
    big[:n, n] = out_effect
    Qb = build_Q_kron(big)
    p0 = np.zeros(2 ** (n + 1))
    p0[int(np.r_[x, 0] @ (1 << np.arange(n + 1)))] = 1.0
    d = state_matrix(n + 1)[:, n].astype(float)
    E = sla.expm(t * Qb)
    return float(d @ E @ p0), float(d @ Qb @ E @ p0)
