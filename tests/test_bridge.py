"""B1/B2: the bridge to standard survival software. At kappa = 0 the sMHN is a piecewise-exponential
proportional-hazards model, so it must reproduce statsmodels (Poisson GLM on split data) and lifelines."""
import warnings

import numpy as np
import pandas as pd

from smhn import Baseline, SurvivalData, SurvivalEngine, SurvivalParams
from smhn.fit import fit_survival
from smhn.simulate import simulate_survival
from reference import random_model


def _cohort(N=600, seed=31):
    rng = np.random.default_rng(seed)
    n = 4
    lt, _, _ = random_model(n, seed)
    X = rng.integers(0, 2, (N, n))
    Z = np.column_stack([rng.normal(0, 1, N)])
    st = rng.choice(2, size=N, p=[0.6, 0.4])
    bl = Baseline(cuts=(0.0, 1.0, 3.0), n_strata=2)
    truth = SurvivalParams(np.log(0.12), [0.4, -0.3, 0.6, 0.2], [0.25],
                           [[0.0, 0.3, 0.5], [0.6, 0.4, 0.2]], kappa=0.0)
    T, D, _ = simulate_survival(X, lt, truth, bl, rng, Z=Z, stratum=st, censor_times=rng.uniform(0.5, 8, N))
    return lt, SurvivalData(X, T, D, Z, st), bl


def _split(d: SurvivalData, bl: Baseline) -> pd.DataFrame:
    """(start, stop] split by the baseline pieces: one row per patient and piece with exposure."""
    cuts = np.r_[np.asarray(bl.cuts), np.inf]
    rows = []
    for k in range(d.N):
        m_ev = int(bl.piece(d.time[k]))
        for m in range(bl.n_pieces):
            if d.time[k] <= cuts[m]:
                break
            rows.append({"k": k, "s": d.stratum[k], "m": m, "expo": min(d.time[k], cuts[m + 1]) - cuts[m],
                         "d": int(d.event[k] and m == m_ev)})
    return pd.DataFrame(rows)


def test_B1_kappa0_equals_piecewise_exponential_poisson_glm():
    import statsmodels.api as sm
    lt, d, bl = _cohort()
    sp = _split(d, bl)
    cells = [(s, m) for s in range(bl.n_strata) for m in range(bl.n_pieces)][1:]
    design = np.column_stack([np.ones(len(sp)), d.X[sp.k], d.Z[sp.k]]
                             + [((sp.s == s) & (sp.m == m)).to_numpy(float) for s, m in cells])
    glm = sm.GLM(sp.d.to_numpy(), design, family=sm.families.Poisson(), offset=np.log(sp.expo.to_numpy())).fit(tol=1e-13)
    eta = design @ glm.params
    ll_ref = float((sp.d * eta - np.exp(eta) * sp.expo).sum())          # survival log-likelihood at the GLM fit
    eng = SurvivalEngine(d, bl)
    z_glm = glm.params                                                   # same order as the ParamLayout
    assert abs(eng.loglik(lt, np.r_[z_glm, 0.0]) - ll_ref) < 1e-8
    fit = fit_survival(eng, lt, kappa=0.0, gtol=1e-9, ftol=1e-15)
    assert np.abs(eng.layout.pack(fit.params)[:-1] - z_glm).max() < 2e-5
    assert abs(fit.loglik - ll_ref) < 1e-8


def test_B2_kappa0_no_covariates_equals_lifelines_piecewise_exponential():
    from lifelines import PiecewiseExponentialFitter
    rng = np.random.default_rng(32)
    N = 500
    X = np.zeros((N, 1), dtype=int)                                      # no genomic effect
    T = rng.exponential(2.0, N)
    C = rng.uniform(0.5, 6, N)
    d = SurvivalData(X, np.minimum(T, C), (T <= C).astype(int))
    bl = Baseline(cuts=(0.0, 1.0, 2.5))
    eng = SurvivalEngine(d, bl)
    fit = fit_survival(eng, np.zeros((1, 1)), kappa=0.0, gtol=1e-9, ftol=1e-15)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pwe = PiecewiseExponentialFitter(breakpoints=[1.0, 2.5]).fit(d.time, d.event)
    rates_lifelines = 1.0 / pwe.params_.to_numpy()                       # lifelines reports 1 / hazard per piece
    rates = np.exp(fit.params.alpha + fit.params.log_baseline[0])
    assert np.abs(rates - rates_lifelines).max() < 1e-5
    assert abs(fit.loglik - pwe.log_likelihood_) < 1e-6
