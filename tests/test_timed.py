"""smhn.timed: dated genotype observations, against dense matrix exponentials and finite differences."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from smhn.generator import state_bits
from smhn.timed import (TimedData, calendar_generator, emission_rows, event_generators, loglik_fixed_times,
                        loglik_triggered, simulate_timed, transient)
from reference import build_Q_loops


def _theta(n, seed):
    rng = np.random.default_rng(seed)
    th = rng.normal(0, 0.7, (n, n))
    th[np.diag_indices(n)] = rng.normal(-0.3, 0.4, n)
    return th


def test_calendar_generator_is_kappa_times_q():
    th = _theta(4, 0)
    Qi = event_generators(th)
    assert np.abs(calendar_generator(Qi, 0.37).toarray() - 0.37 * build_Q_loops(th)).max() < 1e-14


def test_transient_and_directional_derivatives_match_dense():
    n = 4
    th = _theta(n, 1)
    Qi = event_generators(th)
    G = calendar_generator(Qi, 0.8)
    rng = np.random.default_rng(2)
    start = rng.integers(0, 2**n, 6)
    times = rng.uniform(0.1, 3.0, 6)
    d = rng.uniform(0.05, 0.5, (2**n, 6))                           # per-patient death rates
    Dir = calendar_generator(Qi, 1.0) @ np.diag(np.exp(rng.normal(0, 0.3, 2**n)))
    V, (dV,) = transient(G, start, times, diag_cols=d, directions=[Dir])
    for k in range(6):
        A = G.toarray() - np.diag(d[:, k])
        e = np.zeros(2**n)
        e[start[k]] = 1
        assert np.abs(V[:, k] - sla.expm(times[k] * A) @ e).max() < 1e-12
        h = 1e-6
        fd = (sla.expm(times[k] * (A + h * Dir)) @ e - sla.expm(times[k] * (A - h * Dir)) @ e) / (2 * h)
        assert np.abs(dV[:, k] - fd).max() < 1e-7


def test_emission_rows_are_probabilities():
    Y = np.array([[0, 1, 1], [1, 0, 0]])
    M = emission_rows(Y, 3, fn=0.2, fp=0.05)
    B = state_bits(3)
    assert np.allclose(emission_rows(B, 3, 0.2, 0.05).sum(0), 1.0)    # sums over observations to 1
    z = 0b110                                                            # true events 1 and 2 (bits)
    assert abs(M[0, z] - 0.95 * 0.8 * 0.8) < 1e-15


def _dense_fixed(th, kappa, delta, tau, data, death, fn, fp):
    n = th.shape[0]
    B = state_bits(n)
    Qi = [q.toarray() for q in event_generators(th)]
    G = kappa * sum(np.exp(tau[i]) * Qi[i] for i in range(n)) @ np.diag(np.exp(B @ delta))
    M = emission_rows(data.y, n, fn, fp)
    tot = 0.0
    for k in range(len(data.s)):
        A = G - (np.diag(death) if death is not None else 0)
        e = np.zeros(2**n)
        e[data.start[k]] = 1
        v = sla.expm(data.s[k] * A) @ e
        tot += np.log(M[k] @ v) - (np.log(v.sum()) if death is not None else 0)
    return tot


@pytest.mark.parametrize("with_death,fn,fp", [(False, 0, 0), (True, 0, 0), (True, 0.15, 0.01)])
def test_fixed_time_likelihood_and_gradients(with_death, fn, fp):
    n = 4
    th = _theta(n, 3)
    rng = np.random.default_rng(4)
    kappa, delta, tau = 0.6, rng.normal(0, 0.3, n), rng.normal(0, 0.3, n)
    Qi = event_generators(th)
    death = np.exp(-1.5 + state_bits(n) @ rng.normal(0.3, 0.3, n)) if with_death else None
    x0 = rng.integers(0, 2, (8, n))
    data, _ = simulate_timed(th, kappa, x0, rng, delta=delta, tau=tau, times=rng.uniform(0.3, 2.5, 8),
                             fn=fn, fp=fp)
    val, g = loglik_fixed_times(data, Qi, kappa, delta=delta, tau=tau, death=death, fn=fn, fp=fp,
                                grad=("kappa", "delta", "tau"))
    ref = _dense_fixed(th, kappa, delta, tau, data, death, fn, fp)
    assert abs(val - ref) < 1e-10
    h = 1e-6
    fd_k = (_dense_fixed(th, kappa * np.exp(h), delta, tau, data, death, fn, fp)
            - _dense_fixed(th, kappa * np.exp(-h), delta, tau, data, death, fn, fp)) / (2 * h)
    assert abs(fd_k - g["kappa"]) < 1e-6
    for j in range(n):
        e = np.eye(n)[j] * h
        fd = (_dense_fixed(th, kappa, delta + e, tau, data, death, fn, fp)
              - _dense_fixed(th, kappa, delta - e, tau, data, death, fn, fp)) / (2 * h)
        assert abs(fd - g["delta"][j]) < 1e-6
        fd = (_dense_fixed(th, kappa, delta, tau + e, data, death, fn, fp)
              - _dense_fixed(th, kappa, delta, tau - e, data, death, fn, fp)) / (2 * h)
        assert abs(fd - g["tau"][j]) < 1e-6


def test_triggered_likelihood_matches_dense():
    n = 3
    th = _theta(n, 5)
    rng = np.random.default_rng(6)
    kappa, log_r0, rho = 0.9, np.log(0.4), rng.normal(0.4, 0.2, n)
    x0 = rng.integers(0, 2, (10, n))
    data, _ = simulate_timed(th, kappa, x0, rng, sampling=(log_r0, rho), window=2.0)
    val = loglik_triggered(data, event_generators(th), kappa, log_r0, rho)
    B = state_bits(n)
    r = np.exp(log_r0 + B @ rho)
    A = kappa * build_Q_loops(th) - np.diag(r)
    ref = 0.0
    for k in range(10):
        e = np.zeros(2**n)
        e[data.start[k]] = 1
        if np.isfinite(data.s[k]):
            ref += np.log((emission_rows(data.y[k:k + 1], n) * r) @ sla.expm(data.s[k] * A) @ e)[0]
        else:
            ref += np.log((sla.expm(2.0 * A) @ e).sum())
    assert abs(val - ref) < 1e-10


def test_simulator_reproduces_the_exact_distributions():
    """Empirical genotype frequencies of the simulator vs exact transient probabilities (fixed time, with
    death selection), and the sampling fraction under state-triggered sampling."""
    n = 3
    th = _theta(n, 7)
    rng = np.random.default_rng(8)
    kappa = 0.8
    death = np.exp(-1.2 + state_bits(n) @ np.array([0.5, 0.2, -0.3]))
    N = 40000
    x0 = np.zeros((N, n), int)
    data, z = simulate_timed(th, kappa, x0, rng, times=np.full(N, 1.5), death=death)
    A = kappa * build_Q_loops(th) - np.diag(death)
    v = sla.expm(1.5 * A)[:, 0]
    alive = np.isfinite(data.s)
    assert abs(alive.mean() - v.sum()) < 4 * np.sqrt(v.sum() * (1 - v.sum()) / N)
    zi = z[alive] @ (1 << np.arange(n))
    emp = np.bincount(zi, minlength=2**n) / alive.sum()
    exact = v / v.sum()
    se = np.sqrt(exact * (1 - exact) / alive.sum()) + 1e-12
    assert np.all(np.abs(emp - exact) < 4.5 * se + 1e-4)
    # triggered sampling within a window
    log_r0, rho = np.log(0.5), np.array([0.6, -0.4, 0.3])
    d2, _ = simulate_timed(th, kappa, x0[:20000], rng, sampling=(log_r0, rho), window=1.0)
    r = np.exp(log_r0 + state_bits(n) @ rho)
    p_unsampled = sla.expm(1.0 * (kappa * build_Q_loops(th) - np.diag(r)))[:, 0].sum()
    frac = (~np.isfinite(d2.s)).mean()
    assert abs(frac - p_unsampled) < 4 * np.sqrt(p_unsampled * (1 - p_unsampled) / 20000)


def test_a_generator_too_stiff_for_the_times_is_refused():
    th = _theta(3, 9)
    G = calendar_generator(event_generators(th), 1e4)
    with pytest.raises(FloatingPointError, match="too large"):
        transient(G, [0], [1.0])
    V, _ = transient(G, [0], [1e-4])                                    # the same generator over a short time
    assert abs(V.sum() - 1) < 1e-12
