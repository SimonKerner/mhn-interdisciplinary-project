"""WP3: the exact simulator agrees with the model's survival curve, and the estimators recover the truth."""
import numpy as np

from smhn import Baseline, SurvivalData, SurvivalEngine, SurvivalParams
from smhn.fit import fit_survival, kappa_lr_test, profile_interval, profile_kappa
from smhn.metrics import km_curve
from smhn.simulate import reverse_km_sampler, sample_genotypes, simulate_survival
from smhn.survival import predict_survival
from reference import random_model


def _truth(n=3, seed=41, kappa=0.5):
    lt, _, _ = random_model(n, seed)
    lto = np.vstack([lt, np.random.default_rng(seed).normal(0, 0.5, n)])
    bl = Baseline(cuts=(0.0, 1.0, 3.0))
    p = SurvivalParams(np.log(0.2), [0.8, -0.4, 0.6][:n], np.zeros(0), [[0.0, 0.3, 0.5]], kappa)
    return lt, lto, bl, p


def test_simulated_km_matches_model_survival():
    lt, lto, bl, p = _truth()
    rng = np.random.default_rng(1)
    N = 6000
    X = sample_genotypes(lto, N, rng)
    T, D, X_end = simulate_survival(X, lt, p, bl, rng)                # no censoring
    assert D.all() and np.all((X_end >= X))                             # events are only gained
    times = np.array([0.5, 1.5, 3.0, 5.0])
    S_model = predict_survival(lt, p, X, times, bl).mean(axis=0)
    t_km, S_km = km_curve(T, D)
    S_emp = np.array([S_km[np.searchsorted(t_km, t, side="right") - 1] for t in times])
    se = np.sqrt(S_model * (1 - S_model) / N)
    assert np.all(np.abs(S_emp - S_model) < 4 * se)


def test_two_stage_recovers_beta_and_kappa_profile_covers_truth():
    lt, lto, bl, p = _truth(kappa=0.5)
    rng = np.random.default_rng(2)
    N = 2000
    X = sample_genotypes(lto, N, rng)
    T, D, _ = simulate_survival(X, lt, p, bl, rng, censor_times=rng.uniform(1, 8, N))
    eng = SurvivalEngine(SurvivalData(X, T, D), bl, chunk_size=1024)
    fit = fit_survival(eng, lt, kappa_max=3.0, kappa_starts=(0.1, 1.0))
    assert fit.converged
    assert np.abs(fit.params.beta - p.beta).max() < 0.3
    prof = profile_kappa(eng, lt, grid=np.linspace(0.0, 2.0, 9))
    lo, hi = profile_interval(prof)
    assert lo <= p.kappa <= hi
    test = kappa_lr_test(fit.loglik, prof.loglik[prof.kappa == 0.0].item())
    assert 0.0 <= test["p_value"] <= 1.0


def test_reverse_km_sampler_reproduces_censoring_distribution():
    rng = np.random.default_rng(3)
    C = rng.uniform(0, 5, 4000)
    T = rng.exponential(4, 4000)
    draw = reverse_km_sampler(np.minimum(T, C), (T <= C).astype(int))
    c = draw(20000, rng)
    assert abs(np.mean(c <= 2.5) - 0.5) < 0.03
