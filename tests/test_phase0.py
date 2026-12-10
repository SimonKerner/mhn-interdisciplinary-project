"""Phase-0 check functions: person-time split, hazard trend, reverse Cox, event frequencies by group."""
import numpy as np
import pandas as pd
from scipy import stats

from smhn.phase0 import (adjusted_odds_ratios, frequency_by_group, hazard_by_piece, hazard_trend, reverse_cox,
                         split_person_time)

CUTS = [0.0, 1.0, 2.0, 3.0, 4.0]


def _piecewise_times(rates, cuts, N, rng):
    """Exact draws from a piecewise-constant hazard (last piece open)."""
    T = np.empty(N)
    for k in range(N):
        t, m = 0.0, 0
        while True:
            e = rng.exponential(1.0 / rates[m])
            end = cuts[m + 1] if m + 1 < len(cuts) else np.inf
            if t + e <= end:
                T[k] = t + e
                break
            t, m = end, m + 1
    return T


def test_split_person_time_conserves_exposure_and_deaths():
    rng = np.random.default_rng(0)
    T = rng.exponential(3.0, 500)
    D = rng.integers(0, 2, 500)
    sp = split_person_time(T, D, CUTS, horizon=5.0)
    assert np.isclose(sp.exposure.sum(), np.minimum(T, 5.0).sum())
    assert sp.death.sum() == int(((T <= 5.0) & (D == 1)).sum())
    assert (sp.groupby("patient").death.sum() <= 1).all()
    tab = hazard_by_piece(T, D, CUTS, horizon=5.0)
    assert np.allclose(tab.rate, tab.deaths / tab.person_years)
    assert (tab.rate_lo <= tab.rate).all() and (tab.rate <= tab.rate_hi).all()


def test_hazard_trend_recovers_log_linear_rise_without_bias():
    # true hazard x1.3 per year (piecewise constant on yearly pieces, midpoints 0.5, 1.5, ...); a per-patient
    # midpoint of the time at risk would bias the estimate strongly towards 1 (the bug this test guards)
    rng = np.random.default_rng(1)
    rates = 0.15 * 1.3 ** np.arange(5)
    T = _piecewise_times(rates, CUTS, 20000, rng)
    C = rng.uniform(0.5, 8.0, len(T))
    time, event = np.minimum(T, C), (T <= C).astype(int)
    tr = hazard_trend(time, event, CUTS, horizon=5.0)
    assert tr["ci95"][0] < 1.3 < tr["ci95"][1]
    assert abs(tr["hr_per_year"] - 1.3) < 0.04
    assert tr["nonlinearity_p"] > 0.001                   # the truth is exactly log-linear


def test_hazard_trend_adjusts_for_covariates():
    rng = np.random.default_rng(2)
    N = 6000
    z = rng.integers(0, 2, N).astype(float)
    T = rng.exponential(1.0 / (0.1 * np.exp(1.0 * z)))   # constant hazard in time, strong covariate effect
    C = rng.uniform(0.5, 6.0, N)
    time, event = np.minimum(T, C), (T <= C).astype(int)
    tr = hazard_trend(time, event, CUTS, horizon=5.0, covariates=pd.DataFrame({"z": z}))
    assert tr["adjusted_for"] == ["z"]
    assert tr["ci95"][0] < 1.0 < tr["ci95"][1]


def test_reverse_cox_detects_covariate_dependent_censoring():
    rng = np.random.default_rng(3)
    N = 1500
    z = rng.integers(0, 2, N).astype(float)
    T = rng.exponential(5.0, N)
    C = rng.exponential(np.where(z == 1, 1.0, 4.0))       # z = 1 censored four times as fast
    df = pd.DataFrame({"time": np.minimum(T, C), "event": (T <= C).astype(int), "z": z})
    rc = reverse_cox(df)
    assert rc["events"] == int((df.event == 0).sum())
    assert rc["global_p"] < 1e-6
    assert 3.0 < rc["table"].loc["z", "hr"] < 5.5


def test_frequency_by_group_fisher_and_permutation():
    rng = np.random.default_rng(4)
    N = 600
    g2 = pd.Series(np.where(np.arange(N) < 300, "a", "b"))
    ev = pd.DataFrame({"diff": (rng.random(N) < np.where(g2 == "a", 0.1, 0.4)).astype(int),
                       "same": (rng.random(N) < 0.2).astype(int)})
    t = frequency_by_group(ev, g2)
    a = ev["diff"][g2 == "a"].sum()
    b = ev["diff"][g2 == "b"].sum()
    p_ref = stats.fisher_exact([[a, 300 - a], [b, 300 - b]])[1]
    assert np.isclose(t.loc["diff", "p"], p_ref)
    assert t.loc["diff", "q_bh"] < 1e-6 and t.loc["same", "p"] > 0.01
    # more groups: permutation chi-square; tiny groups are pooled into "other"
    g4 = pd.Series(rng.choice(["s1", "s2", "s3", "s4", "s5"], N, p=[0.4, 0.3, 0.27, 0.02, 0.01]))
    ev4 = pd.DataFrame({"site_effect": (rng.random(N) < np.where(g4 == "s1", 0.4, 0.1)).astype(int),
                        "null": (rng.random(N) < 0.2).astype(int)})
    t4 = frequency_by_group(ev4, g4, min_size=20, n_perm=2000)
    assert set(t4.attrs["group_sizes"]) == {"s1", "s2", "s3", "other"}
    assert t4.loc["site_effect", "p"] < 0.001 and t4.loc["null", "p"] > 0.01


def test_adjusted_odds_ratio_removes_confounding_by_stage():
    # the event depends only on stage, and the exposure (collection type) only shifts the stage mix:
    # the crude frequencies differ, the stage-adjusted odds ratio is ~1
    rng = np.random.default_rng(5)
    N = 4000
    exposure = pd.Series(rng.integers(0, 2, N).astype(float))
    late = (rng.random(N) < np.where(exposure == 1, 0.6, 0.2)).astype(float)
    ev = pd.DataFrame({"e": (rng.random(N) < np.where(late == 1, 0.4, 0.1)).astype(int)})
    crude = frequency_by_group(ev, exposure)
    assert crude.loc["e", "p"] < 1e-6
    adj = adjusted_odds_ratios(ev, exposure, pd.DataFrame({"late": late}))
    assert adj.loc["e", "or_lo"] < 1.0 < adj.loc["e", "or_hi"]
