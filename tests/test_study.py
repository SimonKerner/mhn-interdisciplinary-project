"""WP3 study machinery: calibrated truth reproduces the target rates, a replicate runs end to end, summaries."""
import numpy as np

from smhn import Baseline, SurvivalData
from smhn.phase0 import split_person_time
from smhn.metrics import CensoringKM
from smhn.study import (Truth, baseline_levels, calibrate_truth, run_replicate, simulate_cohort,
                         smoothed_rates, summarize)

LOG_THETA = np.array([[-0.8, 0.0, 0.6],
                      [0.4, -1.2, 0.0],
                      [0.0, -0.5, -1.0],
                      [0.2, 0.0, 0.3]])            # oMHN: last row = effects on the observation rate
CUTS = (0.0, 1.0, 3.0)


def _real_like(seed=0, N=3000):
    """A 'real' cohort with two strata, one covariate, a rising piecewise hazard and uniform censoring."""
    rng = np.random.default_rng(seed)
    st = rng.integers(0, 2, N)
    Z = rng.normal(0, 1, (N, 1))
    rates = np.array([[0.08, 0.12, 0.16], [0.20, 0.30, 0.40]])
    T = np.empty(N)
    for k in range(N):
        t, m = 0.0, 0
        while True:
            e = rng.exponential(1.0 / rates[st[k], m])
            end = CUTS[m + 1] if m + 1 < len(CUTS) else np.inf
            if t + e <= end:
                T[k] = t + e
                break
            t, m = end, m + 1
    C = rng.uniform(0.5, 6.0, N)
    X = rng.integers(0, 2, (N, 3))
    return SurvivalData(X, np.minimum(T, C), (T <= C).astype(int), Z, st, ("a", "b", "c"), ("z",)), rates


def test_baseline_levels_homogeneous_population_is_exact():
    rates = [0.1, 0.2, 0.3]
    lv = baseline_levels(rates, CUTS, np.array([2.0]), np.array([1.0]))
    assert np.allclose(np.exp(lv) * 2.0, rates)
    # with censoring the answer for one type is the same (censoring does not change a constant hazard)
    T = np.random.default_rng(0).uniform(0.1, 8.0, 500)
    lv_c = baseline_levels(rates, CUTS, np.array([2.0]), np.array([1.0]), censor_surv=CensoringKM(T, np.zeros(500)),
                           t_end=8.0)
    assert np.allclose(lv_c, lv, atol=1e-8)


def test_smoothed_rates_close_to_truth():
    data, rates = _real_like()
    r = smoothed_rates(data, Baseline(CUTS, 2))
    assert r.shape == (2, 3)
    assert np.allclose(r, rates, rtol=0.2)


def test_calibrated_truth_reproduces_rates_at_kappa0_and_roundtrips(tmp_path):
    data, _ = _real_like()
    bl = Baseline(CUTS, 2)
    truth = calibrate_truth("toy", data, LOG_THETA, bl, beta=[0.5, -0.3, 0.4], gamma=[0.3])
    p = tmp_path / "truth.json"
    truth.save(p)
    t2 = Truth.load(p)
    assert np.allclose(t2.log_theta, truth.log_theta) and np.allclose(t2.params.log_baseline, truth.params.log_baseline)
    assert t2.baseline == truth.baseline and t2.event_names == ("a", "b", "c")
    # simulated crude rates per stratum and piece match the calibration target at kappa = 0
    sim = simulate_cohort(truth, 60000, 0.0, np.random.default_rng(1))
    sp = split_person_time(sim.time, sim.event, CUTS)
    sp["s"] = sim.stratum[sp.patient.to_numpy()]
    g = sp.groupby(["s", "piece"]).agg(d=("death", "sum"), py=("exposure", "sum"))
    crude = (g.d / g.py).to_numpy().reshape(2, 3)
    target = np.asarray(truth.info["smoothed_rates"])
    assert np.allclose(crude, target, rtol=0.05)          # selection + censoring accounted for


def test_replicate_end_to_end_and_summary():
    data, _ = _real_like(N=1500)
    truth = calibrate_truth("toy", data, LOG_THETA, Baseline(CUTS, 2), beta=[0.5, -0.3, 0.4], gamma=[0.3])
    recs = []
    for rep, kappa in enumerate((0.0, 0.5)):
        r = run_replicate(truth, 400, kappa, seed=10 + rep, profile_grid=[0.0, 0.25, 0.5, 1.0, 2.0],
                          joint=(rep == 1), kappa_starts=(0.1,))
        assert r["converged_kappa0"] and r["ll_free"] >= r["ll_kappa0"] - 1e-9
        assert 0.0 <= r["p_kappa"] <= 1.0 and r["kappa_lo"] <= r["ts_kappa"] + 1e-9 <= r["kappa_hi"] + 1e-6
        # coverage by test inversion: the fit at the true kappa is the profile point there (kappa = 0: the null
        # fit), and it decides coverage like the grid interval does
        prof = dict(zip(r["profile"]["kappa"], r["profile"]["loglik"]))
        assert abs(r["ll_at_truth"] - prof[kappa]) < 1e-3
        assert r["kappa_covered"] == (r["lr_at_truth"] <= 3.8415) == r["kappa_covered_grid"]
        assert not r["truth_fit_better"]
        recs.append(r)
    assert recs[0]["ll_at_truth"] == recs[0]["ll_kappa0"] and "fit_truth" in recs[1]["timing"]
    # the fit at the true kappa keeps the better of its two starts (free fit, kappa = 0 fit)
    assert len(recs[1]["ll_at_truth_starts"]) == 2 and recs[1]["ll_at_truth"] == max(recs[1]["ll_at_truth_starts"])
    assert "network_shift_max" in recs[1] and "network_shift_max" not in recs[0]
    # constant baseline in the fit (misspecification scenario), oracle network
    r = run_replicate(truth, 300, 0.0, seed=3, oracle_theta=True, fit_baseline=Baseline((0.0,), 2), kappa_starts=(0.1,))
    assert r["theta_error_max"] == 0.0
    # score test only: no free fit, LR test or coverage; the kappa = 0 fit is the same as in the full replicate
    s = run_replicate(truth, 400, 0.0, seed=10, free_fit=False)
    assert "p_kappa" not in s and "ll_free" not in s and 0.0 <= s["p_score"] <= 1.0
    assert abs(s["ll_kappa0"] - recs[0]["ll_kappa0"]) < 1e-6 and abs(s["score_z"] - recs[0]["score_z"]) < 1e-3
    tab = summarize(recs + [r])
    assert len(tab) == 3 and set(tab.reps) == {1}
    assert {"reject_rate", "reject_rate_score", "coverage", "beta_rmse_mean", "beta_rmse_ph_mean", "optimizer_miss",
            "kappa_hi_median"} <= set(tab.columns)
    assert tab.coverage.notna().all()                     # also where no profile was run (oracle replicate)
    both = summarize(recs[:1] + [s])                      # full and score-only records of the same cohort
    assert both.reps.item() == 2 and both.score_reps.item() == 2 and np.isfinite(both.reject_rate.item())


def test_truth_roundtrip_keeps_shared_baseline_shape(tmp_path):
    from dataclasses import replace

    data, _ = _real_like(N=500)
    truth = calibrate_truth("toy", data, LOG_THETA, Baseline(CUTS, 2), beta=[0.5, -0.3, 0.4], gamma=[0.3])
    shared = Baseline(CUTS, 2, shape="shared", interactions=(((0,), (0,)),))
    t = replace(truth, baseline=shared)
    t.save(tmp_path / "t.json")
    assert Truth.load(tmp_path / "t.json").baseline == shared
