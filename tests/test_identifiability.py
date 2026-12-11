"""Identifiability of the clock: the limitations, proved numerically, and what removes them.

Notation as in docs/clock_evidence_2026-12-11.md and docs/proof_and_feasibility_2026-12-11.md.
Everything here is dense, small-n reference code (numpy/scipy only), independent of the smhn engine.

L1  The genotype distribution at an observation event that the chain triggers itself (oMHN cross-section) is
    invariant under ANY state-dependent change of speed s(x) > 0, not only the log-linear ones of T8.
L2  Locally, the oMHN cross-section identifies (theta, omega) exactly up to the n gauge directions delta:
    the Jacobian has rank n^2 and its null space is spanned by the gauge directions (n = 5, 6).
L3  Survival data do not depend on kappa at all when the events do not change the death rate (beta = 0).
L4  Data-processing bound: the Fisher information about kappa in (T, delta) is below the information in the
    hidden genotype path, E[int Lambda(X_t) dt] / kappa; the death channel loses most of it.
P1  A genotype observed at a known time after a known start detects a change of speed.
P2  Dated pairs alone identify kappa*Q only (kappa is confounded with the base rates); pairs + cross-section
    identify (theta, omega, kappa) completely: the joint Jacobian has full rank n^2 + n + 1.
P3  Constructive: on the MHN's acyclic state space the transition matrix at ONE known time s > 0 determines the
    calendar generator G = kappa Q_theta E_delta (its only real logarithm with real spectrum is the principal
    one); with theta from the cross-section in any gauge, the log-rates out of the empty genotype and the n
    singletons give log kappa and delta by linear least squares. kappa is gauge-invariant (the gauge never
    touches the base rates theta_ii), delta moves with the gauge (delta_cMHN = delta_oMHN + omega).
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from reference import build_Q_loops, state_matrix


# ----------------------------------------------------------------------------------------------- helpers
def random_omhn(n, seed, scale=0.7):
    rng = np.random.default_rng(seed)
    th = rng.normal(0, scale, (n, n))
    th[np.diag_indices(n)] = rng.normal(-0.7, 0.4, n)
    om = rng.normal(0, 0.6, n)
    return th, om


def cross_section(th, om, speed=None):
    """P(state at the observation event): p = U_s (U_s - Q_s)^-1 e_0 with every exit rate of x times speed[x]."""
    n = th.shape[0]
    X = state_matrix(n).astype(float)
    Q = build_Q_loops(th)
    u = np.exp(X @ om)
    s = np.ones(2**n) if speed is None else np.asarray(speed, float)
    e0 = np.zeros(2**n)
    e0[0] = 1.0
    return (u * s) * np.linalg.solve(np.diag(u * s) - Q * s[None, :], e0)


def gauge_shift(th, om, delta):
    n = th.shape[0]
    return th + np.tile(delta, (n, 1)) * (1 - np.eye(n)), om + delta


def num_jacobian(f, x, h=1e-6):
    f0 = f(x)
    J = np.empty((f0.size, x.size))
    for k in range(x.size):
        e = np.zeros_like(x)
        e[k] = h
        J[:, k] = (f(x + e) - f(x - e)) / (2 * h)
    return J


# ----------------------------------------------------------------------------------------------- L1
@pytest.mark.parametrize("seed", range(5))
def test_L1_cross_section_invariant_under_any_state_dependent_speed(seed):
    th, om = random_omhn(4, seed)
    s = np.exp(np.random.default_rng(100 + seed).normal(0, 1.5, 16))       # not log-linear in x
    assert np.abs(cross_section(th, om, s) - cross_section(th, om)).max() < 1e-13


def test_L1_cmhn_only_a_constant_speed_is_invisible():
    """For a cMHN (u = 1) a state-dependent speed is visible unless it is constant: the observation rate is
    then itself unchanged, so only a common factor of all rates (kappa_pre) stays hidden."""
    th, _ = random_omhn(4, 7)
    om0 = np.zeros(4)
    p = cross_section(th, om0)
    X = state_matrix(4).astype(float)
    Q = build_Q_loops(th)
    e0 = np.zeros(16)
    e0[0] = 1
    for s in (2.5 * np.ones(16), np.exp(X @ np.array([0.3, -0.2, 0.5, 0.1]))):
        p_s = np.linalg.solve(np.eye(16) - Q * s[None, :], e0)             # progression faster, observation not
        changed = np.abs(p_s - p).max()
        assert changed > 1e-3                                              # visible: relative speed changed
    # a common factor of ALL rates, observation included, is invisible (kappa_pre)
    assert np.abs(cross_section(th, om0, 3.0 * np.ones(16)) - p).max() < 1e-13


# ----------------------------------------------------------------------------------------------- L2
@pytest.mark.parametrize("n,seed", [(5, 0), (5, 1), (6, 2)])
def test_L2_omhn_cross_section_identifies_everything_but_the_gauge(n, seed):
    th, om = random_omhn(n, seed)
    off = ~np.eye(n, dtype=bool)

    def unpack(z):
        t = np.diag(z[:n]).astype(float)
        t[off] = z[n:n + n * (n - 1)]
        return t, z[n + n * (n - 1):]

    z0 = np.r_[np.diag(th), th[off], om]
    J = num_jacobian(lambda z: cross_section(*unpack(z)), z0)
    sv = np.linalg.svd(J, compute_uv=False)
    p = n * n + n
    rank = int((sv > 1e-7 * sv[0]).sum())
    assert rank == n * n, (rank, sv[-n - 2:])
    assert sv[n * n - 1] > 1e-4 * sv[0]                                     # a clear gap, not a numerical accident
    # the null space is exactly the gauge: theta_ij + delta_j (i != j), omega_j + delta_j
    G = np.zeros((p, n))
    for j in range(n):
        D = np.zeros((n, n))
        D[:, j] = 1.0
        D[j, j] = 0.0
        G[:, j] = np.r_[np.zeros(n), D[off], np.eye(n)[j]]
    assert np.abs(J @ G).max() < 1e-7
    assert np.linalg.matrix_rank(G) == n


# ----------------------------------------------------------------------------------------------- L3
def test_L3_survival_does_not_depend_on_kappa_when_beta_is_zero():
    th, _ = random_omhn(4, 3)
    Q = build_Q_loops(th)
    M = 0.12 * np.eye(16)                                                   # beta = 0: same death rate everywhere
    for x0 in (0, 5):
        e = np.zeros(16)
        e[x0] = 1
        S = [sla.expm(t * (k * Q - M)) @ e for k in (0.0, 0.3, 3.0) for t in (0.5, 2.0, 7.0)]
        S = np.array([v.sum() for v in S]).reshape(3, 3)
        assert np.abs(S - S[0]).max() < 1e-12


# ----------------------------------------------------------------------------------------------- L4
def _survival_and_path_information(th, alpha, beta, kappa, x0, tau, n_grid=4000):
    """Fisher information about kappa (i) from (min(T, tau), delta) and (ii) from the whole genotype path until
    death or tau. Exact up to quadrature (fine grid, central differences in kappa)."""
    n = th.shape[0]
    X = state_matrix(n).astype(float)
    Q = build_Q_loops(th)
    mu = np.exp(alpha + X @ beta)
    lam = -np.diag(Q)                                                       # Lambda(x), MHN units
    t = np.linspace(0, tau, n_grid + 1)
    dt = t[1] - t[0]
    e = np.zeros(2**n)
    e[x0] = 1

    def curves(k):
        E = sla.expm(dt * (k * Q - np.diag(mu)))
        V = np.empty((n_grid + 1, 2**n))
        V[0] = e
        for i in range(n_grid):
            V[i + 1] = E @ V[i]
        return V

    h = 1e-5
    Vp, V0, Vm = curves(kappa + h), curves(kappa), curves(kappa - h)
    f = lambda V: V @ mu
    S = lambda V: V.sum(1)
    dlf = (np.log(f(Vp)) - np.log(f(Vm))) / (2 * h)
    dlS = (np.log(S(Vp)) - np.log(S(Vm))) / (2 * h)
    g = dlf**2 * f(V0)
    I_surv = float(((g[:-1] + g[1:]) / 2).sum() * dt + dlS[-1] ** 2 * S(V0)[-1])
    occ = V0 @ lam                                                          # E[Lambda(X_t); alive at t]
    I_path = float(((occ[:-1] + occ[1:]) / 2).sum() * dt / kappa)
    return I_surv, I_path


@pytest.mark.parametrize("seed", range(3))
def test_L4_death_channel_loses_most_information_about_kappa(seed):
    th, _ = random_omhn(4, 20 + seed)
    beta = np.random.default_rng(seed).normal(0.3, 0.5, 4)
    I_surv, I_path = _survival_and_path_information(th, np.log(0.15), beta, 0.25, 0, tau=5.0)
    assert 0 < I_surv < I_path                                              # data-processing inequality
    assert I_surv / I_path < 0.5                                            # and the loss is large


# ----------------------------------------------------------------------------------------------- P1, P2
def test_P1_known_time_observation_detects_a_change_of_speed():
    th, om = random_omhn(4, 11)
    s = np.exp(np.random.default_rng(5).normal(0, 1.0, 16))
    Q = build_Q_loops(th)
    e = np.zeros(16)
    e[1] = 1
    assert np.abs(cross_section(th, om, s) - cross_section(th, om)).max() < 1e-13     # invisible at diagnosis
    assert np.abs(sla.expm(Q * s[None, :]) @ e - sla.expm(Q) @ e).max() > 0.05         # visible one unit later


@pytest.mark.parametrize("n,seed", [(5, 0), (5, 4)])
def test_P2_pairs_identify_kappa_only_together_with_the_cross_section(n, seed):
    th, om = random_omhn(n, seed)
    off = ~np.eye(n, dtype=bool)
    s_obs = 1.0

    def unpack(z):
        t = np.diag(z[:n]).astype(float)
        t[off] = z[n:n + n * (n - 1)]
        return t, z[n + n * (n - 1):n * n + n], z[-1]

    def pairs(z):
        t, _, logk = unpack(z)
        return sla.expm(s_obs * np.exp(logk) * build_Q_loops(t)).ravel()    # P(x_s = y | x_0) for all (y, x_0)

    def joint(z):
        t, o, _ = unpack(z)
        return np.r_[cross_section(t, o), pairs(z)]

    z0 = np.r_[np.diag(th), th[off], om, np.log(0.3)]
    p = z0.size
    sv_pairs = np.linalg.svd(num_jacobian(pairs, z0), compute_uv=False)
    sv_joint = np.linalg.svd(num_jacobian(joint, z0), compute_uv=False)
    rank_pairs = int((sv_pairs > 1e-7 * sv_pairs[0]).sum())
    rank_joint = int((sv_joint > 1e-7 * sv_joint[0]).sum())
    # pairs see kappa * Q: kappa and a common shift of all base rates theta_ii are one direction, and omega not at all
    assert rank_pairs == p - 1 - n, rank_pairs
    assert rank_joint == p, (rank_joint, sv_joint[-3:])
    assert sv_joint[-1] > 1e-6 * sv_joint[0]


@pytest.mark.parametrize("seed", [3, 4])
def test_P3_one_dated_time_point_determines_the_calendar_generator_then_kappa_and_delta(seed):
    n = 4
    th, om = random_omhn(n, seed)
    rng = np.random.default_rng(100 + seed)
    kappa, delta = 0.37, rng.normal(0, 0.5, n)
    X = state_matrix(n).astype(int)
    G = kappa * build_Q_loops(th) @ np.diag(np.exp(X @ delta))
    for s in (0.3, 2.0, 5.0):
        P = sla.expm(s * G)
        L = sla.logm(P)
        assert np.abs(np.imag(L)).max() < 1e-10
        assert np.abs(np.real(L) / s - G).max() < 1e-7 * max(1.0, np.abs(G).max())
    Gh = np.real(sla.logm(sla.expm(2.0 * G))) / 2.0
    starts = [0] + [1 << j for j in range(n)]                          # empty genotype and the singletons

    def solve(theta):
        rows, rhs = [], []
        for x in starts:
            for i in range(n):
                if not X[x, i]:
                    rows.append(np.r_[1.0, X[x]])
                    rhs.append(np.log(Gh[x | (1 << i), x]) - theta[i, i] - theta[i] @ X[x])
        sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
        return sol
    sol = solve(th)                                                       # oMHN gauge
    assert abs(sol[0] - np.log(kappa)) < 1e-7 and np.abs(sol[1:] - delta).max() < 1e-7
    th_c, _ = gauge_shift(th, om, -om)                                    # the cMHN-equivalent network
    sol_c = solve(th_c)
    assert abs(sol_c[0] - np.log(kappa)) < 1e-7                         # kappa does not depend on the gauge
    assert np.abs(sol_c[1:] - (delta + om)).max() < 1e-7                 # delta does
