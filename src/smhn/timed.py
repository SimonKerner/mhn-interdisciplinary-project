"""Dated genotype observations after diagnosis: the data that identify the clock.

Why: a cross-section seen at an observation event that the tumour triggers itself is invariant under any
state-dependent change of speed (docs/proof_and_feasibility_2026-12-11.md, L1), and death times carry little
information about the speed (L3, L4). A genotype observed at a KNOWN time after a KNOWN start (diagnosis)
breaks the invariance (P1, P2). This module gives the exact likelihood of such observations and a simulator.

Model after diagnosis (calendar time, years). With Q_i the generator of event i (column convention,
Q[y, x] = rate x -> y) and E_delta = diag(exp(delta^T x)),

    G = kappa * sum_i exp(tau_i) Q_i E_delta,

where kappa is the clock (per year), delta the holding-time (gauge) directions of T8 and tau the
event-specific speed factors (Schill's treatment edges; tau = 0 gives one common clock). Optionally:

* death, a rate d(x) per state (and patient), so that a later genotype exists only for patients alive then;
* sampling, a state-dependent rate r(x) = r0 * exp(rho^T x) of taking the second sample, for designs in which
  the biopsy is triggered by the course of the disease (it is then an observation event of the chain, but
  its time is known, so the clock stays identified);
* misclassification of the later genotype, per event: present -> absent with probability fn,
  absent -> present with probability fp.

Likelihood of one patient with genotype x0 at diagnosis:

* fixed sampling time s (protocol): P(y | x0, alive at s) = m_y^T e^{sA} e_x0 / 1^T e^{sA} e_x0 with
  A = G - diag(d) and m_y(z) = P(observe y | true z); without death the denominator is 1.
* state-triggered sampling: density of being sampled at s showing y, m_y^T diag(r) e^{s(G - R)} e_x0, and for a
  patient not sampled by the end of the window W, 1^T e^{W(G - R)} e_x0 (death not modelled in this case).

Everything is exact (uniformization with a Poisson tail below ``tol``); derivatives along any direction of
the generator come from the block system [[A, D], [0, A]] (Van Loan), so gradients are exact as well.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.stats import poisson

from .generator import mhn_rates, state_bits


# ------------------------------------------------------------------------------------------- generators
def event_generators(theta) -> list:
    """Q_i (sparse, column convention) for every event i of the MHN theta (n x n)."""
    theta = np.asarray(theta, dtype=float)
    n = theta.shape[0]
    N = 2**n
    R = np.asarray(mhn_rates(theta))
    B = state_bits(n)
    out = []
    for i in range(n):
        xs = np.where(B[:, i] == 0)[0]
        out.append((sp.csr_matrix((R[xs, i], (xs + (1 << i), xs)), shape=(N, N)) - sp.diags(R[:, i])).tocsr())
    return out


def calendar_generator(Qi, kappa, delta=None, tau=None):
    """G = kappa * sum_i exp(tau_i) Q_i E_delta (sparse)."""
    n = len(Qi)
    tau = np.zeros(n) if tau is None else np.asarray(tau, float)
    G = sum(np.exp(tau[i]) * Qi[i] for i in range(n)) * float(kappa)
    if delta is not None and np.any(np.asarray(delta) != 0):
        G = G @ sp.diags(np.exp(state_bits(n) @ np.asarray(delta, float)))
    return G.tocsr()


def emission_rows(Y, n, fn=0.0, fp=0.0):
    """M[k, z] = P(observe genotype Y[k] | true state z), shape (K, 2^n)."""
    Y = np.asarray(Y)
    B = state_bits(n)                                                # (2^n, n)
    if fn == 0 and fp == 0:
        idx = (Y.astype(np.int64) @ (1 << np.arange(n))).astype(np.int64)
        M = np.zeros((len(Y), 2**n))
        M[np.arange(len(Y)), idx] = 1.0
        return M
    Yf = Y.astype(float)[:, None, :]                                 # (K, 1, n)
    Zb = B[None, :, :]                                               # (1, 2^n, n)
    p = Zb * (Yf * (1 - fn) + (1 - Yf) * fn) + (1 - Zb) * (Yf * fp + (1 - Yf) * (1 - fp))
    return np.prod(p, axis=2)


# ------------------------------------------------------------------------------------------- propagation
def _apply(G, diag_cols, V):
    """(G - diag) V where diag_cols is None, (N,) or (N, K)."""
    out = G @ V
    if diag_cols is not None:
        out = out - (diag_cols if diag_cols.ndim == 2 else diag_cols[:, None]) * V
    return out


MAX_TERMS = 5000


def transient(G, start, times, diag_cols=None, directions=(), tol=1e-13, max_terms=None):
    """Columns v_k = exp(t_k A) e_{start_k} for A = G - diag(diag_cols), and their derivatives along each
    direction D (a sparse matrix, or a tuple (D_sparse_or_None, diag_or_None) meaning D_sparse - diag)
    via the block system [[A, D], [0, A]]. Returns V (N, K) and a list of dV (N, K).

    Raises FloatingPointError when uniformization would need more than ``max_terms`` (default MAX_TERMS)
    terms: such a generator is far too stiff for the data's times, and an optimiser that wanders there gets
    a refusal rather than a long wait or a truncated series (as the smhn survival engine does)."""
    N = G.shape[0]
    start = np.asarray(start, dtype=np.int64)
    times = np.asarray(times, dtype=float)
    K = len(start)
    exit_ = -G.diagonal()
    if diag_cols is not None:
        dc = diag_cols if diag_cols.ndim == 2 else diag_cols[:, None]
        lam = float((exit_[:, None] + dc).max())
    else:
        lam = float(exit_.max())
    lam = max(lam, 1e-12) * (1 + 1e-9)
    x = lam * times
    J = int(poisson.isf(tol, max(x.max(), 1e-12))) + 3
    cap = MAX_TERMS if max_terms is None else max_terms
    if J > cap:
        raise FloatingPointError(f"uniformization needs {J} terms (rate x time = {x.max():.4g}); too large")
    W = poisson.pmf(np.arange(J + 1)[:, None], x[None, :])          # (J+1, K)
    E0 = np.zeros((N, K))
    E0[start, np.arange(K)] = 1.0
    U = E0
    V = W[0][None, :] * U
    dirs = []
    for D in directions:
        Ds, Dd = (D, None) if not isinstance(D, tuple) else D
        dirs.append((Ds, Dd))
    T = [np.zeros((N, K)) for _ in dirs]
    dV = [np.zeros((N, K)) for _ in dirs]
    for j in range(1, J + 1):
        newT = []
        for (Ds, Dd), Tm in zip(dirs, T):
            dir_term = np.zeros((N, K))
            if Ds is not None:
                dir_term = dir_term + Ds @ U
            if Dd is not None:
                dir_term = dir_term - (Dd if Dd.ndim == 2 else Dd[:, None]) * U
            newT.append(Tm + _apply(G, diag_cols, Tm) / lam + dir_term / lam)
        U = U + _apply(G, diag_cols, U) / lam
        T = newT
        V = V + W[j][None, :] * U
        for a, Tm in enumerate(T):
            dV[a] = dV[a] + W[j][None, :] * Tm
    return V, dV


# ------------------------------------------------------------------------------------------- data
@dataclass
class TimedData:
    """Genotype at diagnosis x0 (N x n), time s of the later sample (years, nan = not sampled within the
    window), genotype y observed then (N x n; rows of unsampled patients are ignored)."""

    x0: np.ndarray
    s: np.ndarray
    y: np.ndarray
    window: float = np.inf

    def __post_init__(self):
        self.x0 = np.asarray(self.x0).astype(np.int8)
        self.y = np.asarray(self.y).astype(np.int8)
        self.s = np.asarray(self.s, dtype=float)
        if self.x0.shape != self.y.shape or len(self.s) != len(self.x0):
            raise ValueError("x0, y and s must describe the same patients")

    @property
    def n(self):
        return self.x0.shape[1]

    @property
    def sampled(self):
        return np.isfinite(self.s)

    @property
    def start(self):
        return (self.x0.astype(np.int64) @ (1 << np.arange(self.n))).astype(np.int64)


# ------------------------------------------------------------------------------------------- likelihoods
def loglik_fixed_times(data: TimedData, Qi, kappa, *, delta=None, tau=None, death=None, fn=0.0, fp=0.0,
                       grad=("kappa",)):
    """Log-likelihood of later genotypes taken at fixed (not state-triggered) times, conditional on being
    alive then if ``death`` (rates per state, (N,) or per patient (N, K)) is given.

    ``grad`` lists the parameters to differentiate: "kappa" (d/d log kappa), "delta" (n), "tau" (n).
    Returns (value, dict of gradients)."""
    sel = data.sampled
    n = data.n
    Bm = state_bits(n)
    G = calendar_generator(Qi, kappa, delta, tau)
    Ed = np.exp(Bm @ (np.zeros(n) if delta is None else np.asarray(delta, float)))
    tv = np.zeros(n) if tau is None else np.asarray(tau, float)
    dirs, names = [], []
    if "kappa" in grad:
        dirs.append(G)
        names.append(("kappa", None))                               # d/d log kappa: direction G itself
    if "delta" in grad:
        base = sum(np.exp(tv[i]) * Qi[i] for i in range(n)) * float(kappa)
        for j in range(n):
            dirs.append((base @ sp.diags(Ed * Bm[:, j])).tocsr())
            names.append(("delta", j))
    if "tau" in grad:
        for i in range(n):
            dirs.append((float(kappa) * np.exp(tv[i]) * Qi[i] @ sp.diags(Ed)).tocsr())
            names.append(("tau", i))
    dc = None
    if death is not None:
        death = np.asarray(death, float)
        dc = death[:, sel] if death.ndim == 2 else death
    V, dV = transient(G, data.start[sel], data.s[sel], diag_cols=dc, directions=dirs)
    M = emission_rows(data.y[sel], n, fn, fp)                        # (K, N)
    num = np.einsum("kz,zk->k", M, V)
    val = np.log(num)
    den = V.sum(0) if death is not None else None
    if den is not None:
        val = val - np.log(den)
    g = {"kappa": 0.0, "delta": np.zeros(n), "tau": np.zeros(n)}
    for (nm, j), D in zip(names, dV):
        contrib = np.einsum("kz,zk->k", M, D) / num
        if den is not None:
            contrib = contrib - D.sum(0) / den
        s_ = float(contrib.sum())
        if nm == "kappa":
            g["kappa"] = s_
        else:
            g[nm][j] = s_
    return float(val.sum()), g


def loglik_triggered(data: TimedData, Qi, kappa, log_r0, rho, *, delta=None, fn=0.0, fp=0.0):
    """Log-likelihood when the later sample is taken at a state-dependent rate r(x) = exp(log_r0 + rho^T x)
    (an observation event of the chain with a known time) within a window W (data.window); no death."""
    n = data.n
    Bm = state_bits(n)
    r = np.exp(log_r0 + Bm @ np.asarray(rho, float))
    G = calendar_generator(Qi, kappa, delta)
    sel = data.sampled
    total = 0.0
    if sel.any():
        V, _ = transient(G, data.start[sel], data.s[sel], diag_cols=r)
        M = emission_rows(data.y[sel], n, fn, fp)
        total += float(np.log(np.einsum("kz,z,zk->k", M, r, V)).sum())
    if (~sel).any():
        V, _ = transient(G, data.start[~sel], np.full((~sel).sum(), data.window), diag_cols=r)
        total += float(np.log(V.sum(0)).sum())
    return total


# ------------------------------------------------------------------------------------------- simulation
def simulate_timed(theta, kappa, x0, rng, *, delta=None, tau=None, times=None, death=None,
                   sampling=None, window=np.inf, fn=0.0, fp=0.0):
    """Gillespie simulation after diagnosis. Each patient starts at x0[k]; the genotype progresses at the
    calendar rates of G; death (rates per state, optional) ends the path. The later sample is taken either at
    the fixed time times[k] (if alive then) or, with ``sampling`` = (log_r0, rho), at a state-dependent rate
    within ``window``. Returns TimedData (s = nan when no sample) and the true genotype at sampling."""
    theta = np.asarray(theta, float)
    n = theta.shape[0]
    x0 = np.asarray(x0).astype(np.int64)
    if x0.ndim != 2 or x0.shape[1] != n:
        raise ValueError("x0 must be an N x n binary genotype matrix")
    Npat = len(x0)
    lam = np.asarray(mhn_rates(theta))                               # (2^n, n)
    Bm = state_bits(n)
    Ed = np.exp(Bm @ (np.zeros(n) if delta is None else np.asarray(delta, float)))
    tv = np.exp(np.zeros(n) if tau is None else np.asarray(tau, float))
    rates = float(kappa) * lam * tv[None, :] * Ed[:, None]          # calendar rate of event i in state x
    dvec = np.zeros(2**n) if death is None else np.asarray(death, float)
    rvec = np.zeros(2**n) if sampling is None else np.exp(sampling[0] + Bm @ np.asarray(sampling[1], float))
    state = (x0 @ (1 << np.arange(n))).astype(np.int64)
    s_out = np.full(Npat, np.nan)
    z_out = np.zeros((Npat, n), dtype=np.int8)
    for k in range(Npat):
        x, t = int(state[k]), 0.0
        stop = times[k] if sampling is None else window
        while True:
            pr = rates[x]
            tot = pr.sum() + dvec[x] + rvec[x]
            dt = rng.exponential(1.0 / tot) if tot > 0 else np.inf
            if t + dt >= stop:
                if sampling is None:
                    s_out[k] = stop
                    z_out[k] = Bm[x]
                break
            t += dt
            u = rng.random() * tot
            if u < pr.sum():
                i = int(np.searchsorted(np.cumsum(pr), u, side="right"))
                x |= (1 << min(i, n - 1))
            elif u < pr.sum() + dvec[x]:
                break                                                # died before the sample
            else:
                s_out[k] = t
                z_out[k] = Bm[x]
                break
    y = z_out.copy()
    if fn > 0 or fp > 0:
        flip_off = (rng.random(y.shape) < fn) & (y == 1)
        flip_on = (rng.random(y.shape) < fp) & (y == 0)
        y = np.where(flip_off, 0, np.where(flip_on, 1, y)).astype(np.int8)
    return TimedData(x0.astype(np.int8), s_out, y, window=window), z_out
