"""The JAX stage-1 objective reproduces the ``mhn`` package (value, gradient, penalties), so that the
joint fit optimizes exactly mhn's objective plus the survival part."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

import smhn
from smhn.crosssection import PENALTIES, mhn_objective, state_counts
from reference import build_Q_loops, random_model, state_matrix


def _omhn(n, seed):
    lt, _, _ = random_model(n, seed)
    om = np.random.default_rng(seed).normal(0, 0.6, n)
    return np.vstack([lt, om])


def test_distribution_is_exact_and_matches_equivalent_cmhn():
    n = 5
    lto = _omhn(n, 11)
    lt, om = lto[:-1], lto[-1]
    Q = build_Q_loops(lt)
    U = np.diag(np.exp(state_matrix(n) @ om))
    e0 = np.zeros(2**n)
    e0[0] = 1
    p_ref = U @ np.linalg.solve(U - Q, e0)
    p = np.asarray(smhn.state_distribution(lto))
    assert np.abs(p - p_ref).max() < 1e-14
    assert abs(p.sum() - 1) < 1e-12
    lt_star = lt - om[None, :]
    lt_star[np.diag_indices(n)] = np.diag(lt)                     # Theta*_ij = Theta_ij / Omega_j (i != j)
    assert np.abs(np.asarray(smhn.state_distribution(lt_star)) - p).max() < 1e-13


def test_score_and_gradient_match_mhn():
    from mhn.training import likelihood_omhn
    from mhn.training.state_containers import StateContainer
    n = 5
    lto = _omhn(n, 12)
    X = np.random.default_rng(1).integers(0, 2, (300, n)).astype(np.int32)
    X[X.sum(1) > 3] = 0
    counts = state_counts(X)
    grad_ref, score_ref = likelihood_omhn.cpu_gradient_and_score(lto, StateContainer(X))
    score = float(smhn.mhn_score(jnp.asarray(lto), counts))
    grad = np.asarray(jax.grad(lambda t: smhn.mhn_score(t, counts))(jnp.asarray(lto)))
    assert abs(score - score_ref) < 1e-10
    assert np.abs(grad - grad_ref).max() < 1e-10


@pytest.mark.parametrize("name", ["L1", "L2", "SYM_SPARSE"])
def test_penalties_match_mhn(name):
    from mhn.training import penalties_omhn
    ref = {"L1": penalties_omhn.l1, "L2": penalties_omhn.l2, "SYM_SPARSE": penalties_omhn.sym_sparse}[name]
    ref_d = {"L1": penalties_omhn.l1_, "L2": penalties_omhn.l2_, "SYM_SPARSE": penalties_omhn.sym_sparse_deriv}[name]
    lto = _omhn(4, 13)
    pen = PENALTIES[name]
    assert abs(float(pen(jnp.asarray(lto))) - ref(lto)) < 1e-12
    assert np.abs(np.asarray(jax.grad(pen)(jnp.asarray(lto))) - ref_d(lto)).max() < 1e-12


def test_stage1_wrapper_is_at_the_optimum_of_the_jax_objective():
    """fit_progression (mhn, unrounded, polished) ends where the shared objective's gradient is ~0;
    without polishing mhn stops early (scipy's default ftol)."""
    from smhn.progression import fit_progression
    from smhn.simulate import sample_genotypes
    rng = np.random.default_rng(3)
    X = sample_genotypes(_omhn(4, 14), 400, rng)
    grad = jax.grad(lambda t: mhn_objective(t, state_counts(X), 0.01, "L1"))
    raw = fit_progression(X, kind="oMHN", lam=0.01, penalty="L1", polish=False)
    fit = fit_progression(X, kind="oMHN", lam=0.01, penalty="L1")
    assert fit.log_theta.shape == (5, 4)
    assert not np.allclose(raw.log_theta, np.round(raw.log_theta, 2))   # not rounded to 2 decimals
    # mhn stops with gradients ~1e-4 (4e-5 here). The polish runs until f no longer decreases in double
    # precision; with entries inside the smoothed-L1 kink (|theta| ~ 2e-4 < sqrt(eps)) that floor is a gradient
    # of ~1e-8, and where exactly it lands depends on the CPU's rounding (7e-9 on macOS arm64, 1.2e-8 on the
    # CI runner). Test well above the floor and far below mhn's stopping point.
    g_raw = np.abs(np.asarray(grad(jnp.asarray(raw.log_theta)))).max()
    g_fit = np.abs(np.asarray(grad(jnp.asarray(fit.log_theta)))).max()
    assert g_fit < 1e-7 and g_fit < g_raw / 100
    obj = lambda t: float(mhn_objective(jnp.asarray(t), state_counts(X), 0.01, "L1"))
    assert obj(fit.log_theta) <= obj(raw.log_theta)
    # same distribution of genotypes (the networks may differ along the ridge below)
    assert np.abs(np.asarray(smhn.state_distribution(fit.log_theta))
                  - np.asarray(smhn.state_distribution(raw.log_theta))).max() < 1e-3


def test_omhn_ridge_leaves_cross_section_unchanged_but_not_dynamics():
    """For every event j, adding delta to omega_j and to all theta_ij (i != j) leaves P(x) exactly
    unchanged (only theta_ij - omega_j enters), but changes the progression rows used after diagnosis.
    Cross-sectional data alone therefore do not fix these n directions; the penalty does. With mhn's
    L1 penalty and an even number n of events the penalty is flat along them too (median of n values)."""
    from smhn import Baseline, SurvivalParams
    from smhn.survival import predict_survival
    n = 4
    lto = _omhn(n, 15)
    moved = lto.copy()
    j, delta = 1, 0.4
    moved[np.arange(n + 1) != j, j] += delta              # rows i != j of column j, including omega_j
    assert np.abs(np.asarray(smhn.state_distribution(moved)) - np.asarray(smhn.state_distribution(lto))).max() < 1e-14
    p = SurvivalParams(np.log(0.15), np.full(n, 0.5), np.zeros(0), np.zeros((1, 1)), kappa=0.5)
    x = np.array([[1, 0, 0, 0]])
    S_a = predict_survival(lto[:-1], p, x, [3.0], Baseline())[0, 0]
    S_b = predict_survival(moved[:-1], p, x, [3.0], Baseline())[0, 0]
    assert abs(S_a - S_b) > 1e-3
    # the L1 penalty is flat along the ridge when n is even (here n = 4 values per column)
    pen = PENALTIES["L1"]
    col = np.r_[lto[np.arange(n + 1) != j, j]]
    lo, hi = np.sort(-col)[n // 2 - 1], np.sort(-col)[n // 2]    # flat between the two middle values
    a, b = lto.copy(), lto.copy()
    a[np.arange(n + 1) != j, j] += lo + 0.25 * (hi - lo)
    b[np.arange(n + 1) != j, j] += lo + 0.75 * (hi - lo)
    assert abs(float(pen(jnp.asarray(a))) - float(pen(jnp.asarray(b)))) < 1e-4


def test_mhn_retry_on_zero_division_only():
    from smhn.progression import _retry_mhn

    calls = []

    def flaky():                                   # fails once, as mhn's likelihood does on a zero probability
        calls.append(1)
        if len(calls) == 1:
            raise ZeroDivisionError("float division")
        return "fit"

    assert _retry_mhn(flaky) == "fit" and len(calls) == 2

    def always():
        calls.append(1)
        raise ZeroDivisionError("float division")

    calls.clear()
    with pytest.raises(ZeroDivisionError):
        _retry_mhn(always, attempts=3)
    assert len(calls) == 3

    def other():                                   # any other error is not retried
        calls.append(1)
        raise ValueError("bad input")

    calls.clear()
    with pytest.raises(ValueError):
        _retry_mhn(other)
    assert len(calls) == 1
