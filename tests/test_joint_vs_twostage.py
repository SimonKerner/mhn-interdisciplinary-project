"""A2: at kappa = 0 the survival part does not depend on Theta, so the joint fit equals the two-stage fit."""
import numpy as np

from smhn import Baseline, SurvivalData, SurvivalEngine, SurvivalParams
from smhn.crosssection import state_counts
from smhn.fit import fit_joint, fit_two_stage
from smhn.progression import fit_progression
from smhn.simulate import sample_genotypes, simulate_survival
from reference import random_model


def _cohort(N=300, seed=21, kappa=0.0):
    rng = np.random.default_rng(seed)
    n = 3
    lt, _, _ = random_model(n, seed)
    lto = np.vstack([lt, rng.normal(0, 0.5, n)])
    X = sample_genotypes(lto, N, rng)
    truth = SurvivalParams(np.log(0.15), [0.5, -0.3, 0.4], np.zeros(0), np.zeros((1, 2)), kappa)
    bl = Baseline(cuts=(0.0, 2.0))
    T, D, _ = simulate_survival(X, lt, truth, bl, rng, censor_times=rng.uniform(1, 8, N))
    return X, SurvivalData(X, T, D), bl


def test_A2_survival_gradient_wrt_theta_is_zero_at_kappa_0():
    X, d, bl = _cohort()
    lt, _, _ = random_model(3, 21)
    eng = SurvivalEngine(d, bl)
    p = SurvivalParams.initial(d, bl)
    _, _, g_th = eng.value_and_grad(lt, p, grad_theta=True)
    assert np.abs(g_th).max() == 0.0


def test_A2_joint_fit_at_kappa_0_equals_two_stage_fit():
    X, d, bl = _cohort()
    stage1 = fit_progression(X, kind="oMHN", lam=0.01, penalty="SYM_SPARSE")
    eng = SurvivalEngine(d, bl)
    tight = dict(gtol=1e-9, ftol=1e-15)
    ts = fit_two_stage(eng, stage1.log_theta, kappa=0.0, **tight)
    jt = fit_joint(eng, stage1.log_theta, state_counts(X), lam=stage1.lam, penalty=stage1.penalty, kappa=0.0,
                   **tight)
    assert np.abs(jt.log_theta - stage1.log_theta).max() < 1e-6
    assert np.abs(eng.layout.pack(jt.params) - eng.layout.pack(ts.params)).max() < 1e-6
    assert abs(jt.loglik - ts.loglik) < 1e-8
