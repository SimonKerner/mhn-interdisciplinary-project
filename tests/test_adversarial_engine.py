"""Trying to break the survival engine: exact identities and extreme parameters against dense references.

Every check here is either an exact mathematical identity of the model (it must hold to rounding error) or
a comparison with dense scipy matrix exponentials (tests/reference.py) in regimes where a careless
implementation fails: huge and tiny rates, strong promotion and inhibition, very long and very short times,
genotypes with every event present, steps that straddle baseline cuts.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from smhn import Baseline, SurvivalData, SurvivalEngine, SurvivalParams
from smhn.survival import predict_survival
from reference import exact_loglik_terms


def _data(n, N, seed, tmax=7.0, X=None):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (N, n)) if X is None else X
    Z = rng.normal(0, 1, (N, 2))
    st = rng.integers(0, 2, N)
    t = rng.uniform(min(0.02, tmax / 10), tmax, N)
    if tmax > 4.0:
        t[:3] = [1.0, 2.5, 4.0][: min(3, N)]                # exactly on the cuts
    ev = rng.integers(0, 2, N)
    return SurvivalData(X, t, ev, Z, st)


def _params(n, seed, kappa, beta_scale=0.8, alpha=math.log(0.15)):
    rng = np.random.default_rng(seed)
    lb = np.array([[0.0, 0.4, -0.3, 0.6], [0.2, 0.1, 0.5, -0.2]])
    return SurvivalParams(alpha, rng.normal(0, beta_scale, n), np.array([0.3, -0.2]), lb, kappa=kappa)


def _theta(n, seed, scale=0.7, diag=-0.5):
    rng = np.random.default_rng(seed)
    th = rng.normal(0, scale, (n, n))
    th[np.diag_indices(n)] = rng.normal(diag, 0.5, n)
    return th


BL = Baseline(cuts=(0.0, 1.0, 2.5, 4.0), n_strata=2)


# ------------------------------------------------------------------------------------------ exact identities
@pytest.mark.parametrize("kappa", [0.05, 0.7, 6.0])
def test_calendar_speed_is_a_shift_of_the_base_rates(kappa):
    """kappa * Q_theta = Q_(theta + log(kappa) I): the engine must not distinguish the two."""
    n = 4
    th, d = _theta(n, 1), _data(n, 30, 2)
    p = _params(n, 3, kappa)
    p1 = _params(n, 3, 1.0)
    eng = SurvivalEngine(d, BL, dt_max=0.5, chunk_size=16)
    a = eng.loglik_terms(th, p)
    b = eng.loglik_terms(th + math.log(kappa) * np.eye(n), p1)
    assert np.abs(a - b).max() < 1e-10


@pytest.mark.parametrize("c", [12.0, 1 / 365.25])
def test_change_of_time_unit_only_adds_the_jacobian(c):
    """Years -> months (c = 12) or days: times and cuts times c, every rate divided by c. A death density gains
    -log c, a survival probability is unchanged."""
    n = 4
    th, d, p = _theta(n, 4), _data(n, 30, 5), _params(n, 6, 0.4)
    eng = SurvivalEngine(d, BL, dt_max=0.5, chunk_size=16)
    base = eng.loglik_terms(th, p)
    d2 = SurvivalData(d.X, d.time * c, d.event, d.Z, d.stratum)
    bl2 = Baseline(cuts=tuple(np.array(BL.cuts) * c), n_strata=2)
    p2 = SurvivalParams(p.alpha - math.log(c), p.beta, p.gamma, p.log_baseline, kappa=p.kappa / c)
    eng2 = SurvivalEngine(d2, bl2, dt_max=0.5 * c, chunk_size=16)
    assert np.abs(eng2.loglik_terms(th, p2) - (base - d.event * math.log(c))).max() < 1e-9


def test_relabelling_the_events_changes_nothing():
    n = 5
    th, d, p = _theta(n, 7), _data(n, 25, 8), _params(n, 9, 0.6)
    perm = np.random.default_rng(10).permutation(n)
    d2 = SurvivalData(d.X[:, perm], d.time, d.event, d.Z, d.stratum)
    p2 = SurvivalParams(p.alpha, p.beta[perm], p.gamma, p.log_baseline, kappa=p.kappa)
    a = SurvivalEngine(d, BL, dt_max=0.5).loglik_terms(th, p)
    b = SurvivalEngine(d2, BL, dt_max=0.5).loglik_terms(th[np.ix_(perm, perm)], p2)
    assert np.abs(a - b).max() < 1e-10


def test_numerical_settings_do_not_change_the_answer():
    n = 4
    th, d, p = _theta(n, 11), _data(n, 37, 12), _params(n, 13, 1.3)
    ref = SurvivalEngine(d, BL, dt_max=0.1, chunk_size=8).loglik_terms(th, p)
    for dt_max, cs in [(1.0, 16), (5.0, 64), (0.37, 24)]:
        assert np.abs(SurvivalEngine(d, BL, dt_max=dt_max, chunk_size=cs).loglik_terms(th, p) - ref).max() < 1e-11


def test_patients_are_independent_and_additive():
    n = 4
    th, d, p = _theta(n, 14), _data(n, 20, 15), _params(n, 16, 0.5)
    one = SurvivalEngine(d, BL).loglik(th, p)
    dd = SurvivalData(np.r_[d.X, d.X], np.r_[d.time, d.time], np.r_[d.event, d.event],
                      np.r_[d.Z, d.Z], np.r_[d.stratum, d.stratum])
    assert abs(SurvivalEngine(dd, BL).loglik(th, p) - 2 * one) < 1e-9


def test_theta_does_not_matter_at_kappa_zero():
    n = 4
    th, d, p = _theta(n, 17), _data(n, 20, 18), _params(n, 19, 0.0)
    eng = SurvivalEngine(d, BL)
    _, _, gth = eng.value_and_grad(th, p, grad_theta=True)
    assert np.abs(gth).max() < 1e-15
    assert abs(eng.loglik(th, p) - eng.loglik(_theta(n, 99, scale=3.0), p)) < 1e-12


# ------------------------------------------------------------------------------------------ extreme regimes
SCENARIOS = {
    "huge_hazard_ratios": dict(kappa=0.7, beta_scale=4.0),
    "fast_progression": dict(kappa=25.0),
    "long_follow_up": dict(kappa=0.3, tmax=40.0),
    "tiny_times": dict(kappa=0.5, tmax=1e-4),
    "strong_promotion": dict(kappa=0.5, theta_scale=2.5, theta_diag=0.5, dt_max=0.02),
    "strong_inhibition": dict(kappa=0.8, theta_scale=0.0, theta_diag=-0.2, inhibit=-6.0),
    "rare_death": dict(kappa=0.5, alpha=math.log(1e-4)),
    "frequent_death": dict(kappa=0.5, alpha=math.log(5.0)),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_extreme_regimes_match_dense_matrix_exponentials(name):
    s = SCENARIOS[name]
    n = 4
    th = _theta(n, 21, scale=s.get("theta_scale", 0.7), diag=s.get("theta_diag", -0.5))
    if "inhibit" in s:
        th = th + s["inhibit"] * (1 - np.eye(n))
    d = _data(n, 24, 22, tmax=s.get("tmax", 7.0))
    p = _params(n, 23, s["kappa"], beta_scale=s.get("beta_scale", 0.8), alpha=s.get("alpha", math.log(0.15)))
    eng = SurvivalEngine(d, BL, dt_max=s.get("dt_max", 0.25), chunk_size=24)
    ll = eng.loglik_terms(th, p)
    ref = exact_loglik_terms(th, p, BL, d.X, d.time, d.event, d.Z, d.stratum)
    assert np.all(np.isfinite(ll))
    assert np.abs(ll - ref).max() < 1e-8 * max(1.0, np.abs(ref).max())


def test_too_stiff_for_the_grid_is_refused_not_truncated():
    """Exit rates of thousands per year with 3-month steps: the engine must refuse (and say why) rather than
    drop probability mass; with a finer grid the same case is exact (scenario strong_promotion above)."""
    n = 4
    th = _theta(n, 21, scale=2.5, diag=0.5)
    d = _data(n, 24, 22)
    p = _params(n, 23, 0.5)
    with pytest.raises(FloatingPointError, match="too large"):
        SurvivalEngine(d, BL, dt_max=0.25, chunk_size=24).loglik_terms(th, p)


def test_every_event_present_leaves_only_death():
    """From the full genotype nothing can happen but death: S(t) = exp(-integral of the hazard), whatever kappa."""
    n = 4
    X = np.ones((6, n), dtype=int)
    d = _data(n, 6, 24, X=X)
    p = _params(n, 25, 3.0)
    th = _theta(n, 26)
    ll = SurvivalEngine(d, BL).loglik_terms(th, p)
    p0 = SurvivalParams(p.alpha, p.beta, p.gamma, p.log_baseline, kappa=0.0)
    assert np.abs(ll - SurvivalEngine(d, BL).loglik_terms(th, p0)).max() < 1e-12


def test_survival_is_a_proper_distribution():
    """S decreases from 1 towards 0, and int_0^T f + S(T) = 1 (density integrated by Simpson's rule)."""
    n = 4
    th, p = _theta(n, 27), _params(n, 28, 0.9)
    X = np.random.default_rng(29).integers(0, 2, (5, n))
    times = np.linspace(0, 12, 241)
    S = predict_survival(th, p, X, times, BL, Z=np.zeros((5, 2)), stratum=np.zeros(5, int))
    assert np.all(np.diff(S, axis=1) <= 1e-14) and np.all(S >= 0) and np.all(np.abs(S[:, 0] - 1) < 1e-14)
    # density on a grid inside one baseline piece (4, 12]: no jumps of the hazard there
    tt = np.linspace(4.0, 12.0, 401)
    tt[0] += 1e-10                                                             # right limit at the cut
    f = np.empty((5, len(tt)))
    for j, t in enumerate(tt):
        dj = SurvivalData(X, np.full(5, t), np.ones(5, int), np.zeros((5, 2)), np.zeros(5, int))
        f[:, j] = np.exp(SurvivalEngine(dj, BL).loglik_terms(th, p))
    h = (12.0 - 4.0) / 400
    simpson = h / 3 * (f[:, 0] + f[:, -1] + 4 * f[:, 1:-1:2].sum(1) + 2 * f[:, 2:-1:2].sum(1))
    S4, S12 = S[:, np.searchsorted(times, 4.0)], S[:, -1]
    assert np.abs((S4 - S12) - simpson).max() < 1e-5


@pytest.mark.parametrize("kappa,beta_scale", [(0.0, 0.8), (0.6, 0.8), (8.0, 3.0)])
def test_gradient_matches_finite_differences_in_hard_regimes(kappa, beta_scale):
    n = 4
    th, d = _theta(n, 30), _data(n, 16, 31)
    p = _params(n, 32, kappa, beta_scale=beta_scale)
    eng = SurvivalEngine(d, BL, dt_max=0.5, chunk_size=16)
    _, g, gth = eng.value_and_grad(th, p, grad_theta=True)
    z = eng.layout.pack(p)
    h = 1e-6
    for k in range(len(z)):
        if k == eng.layout.i_kappa and kappa == 0.0:
            zp = z.copy(); zp[k] += h
            fd = (eng.loglik(th, zp) - eng.loglik(th, z)) / h
            tol = 1e-4
        else:
            zp, zm = z.copy(), z.copy(); zp[k] += h; zm[k] -= h
            fd = (eng.loglik(th, zp) - eng.loglik(th, zm)) / (2 * h)
            tol = 1e-5
        assert abs(fd - g[k]) < tol * max(1.0, abs(fd)), (k, fd, g[k])
    for (i, j) in [(0, 0), (1, 2), (3, 1)]:
        tp, tm = th.copy(), th.copy(); tp[i, j] += h; tm[i, j] -= h
        fd = (eng.loglik(tp, p) - eng.loglik(tm, p)) / (2 * h)
        assert abs(fd - gth[i, j]) < 1e-5 * max(1.0, abs(fd))
