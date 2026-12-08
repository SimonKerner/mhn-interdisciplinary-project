"""Quick start: simulate a cohort, fit stage 1 (oMHN), the two-stage and joint sMHN, profile kappa, evaluate.

Run: python examples/quickstart.py      (about a minute on a laptop)
"""
import numpy as np

from smhn import Baseline, SurvivalData, SurvivalEngine, SurvivalParams
from smhn.crosssection import state_counts
from smhn.fit import fit_joint, fit_survival, fit_two_stage, kappa_lr_test, profile_interval, profile_kappa
from smhn.metrics import integrated_brier_score, uno_c
from smhn.progression import fit_progression
from smhn.simulate import sample_genotypes, simulate_survival
from smhn.survival import predict_survival

rng = np.random.default_rng(2026)

# --- a known truth: 4 events, oMHN progression network, death row, piecewise baseline -----------------
log_theta = np.array([[-0.7, 0.0, 0.0, 0.8],
                      [0.0, -1.0, -1.5, 0.0],
                      [0.0, -1.5, -1.6, 0.0],
                      [0.5, 0.0, 0.0, -1.4],
                      [0.3, 0.0, 0.2, -0.2]])          # last row: effects on the observation (diagnosis) rate
baseline = Baseline(cuts=(0.0, 1.0, 3.0))           # pieces (0,1], (1,3], (3,inf) years
truth = SurvivalParams(alpha=np.log(0.10), beta=[0.6, 0.3, -0.2, 0.7], gamma=[0.3],
                       log_baseline=[[0.0, 0.3, 0.4]], kappa=0.4)

N = 800
X = sample_genotypes(log_theta, N, rng)
Z = rng.normal(0, 1, (N, 1))                         # e.g. standardized age
T, D, _ = simulate_survival(X, log_theta[:-1], truth, baseline, rng, Z=Z, censor_times=rng.uniform(1, 8, N))
data = SurvivalData(X, T, D, Z)
train, test = np.arange(600), np.arange(600, N)

# --- stage 1: progression network from the genotypes (mhn, oMHN, unrounded and polished) --------------
stage1 = fit_progression(X[train], kind="oMHN", penalty="SYM_SPARSE", lam=1.0 / len(train))

# --- stage 2: survival with the network fixed; B3 = the same model at kappa = 0 -------------------------
eng = SurvivalEngine(data.subset(train), baseline)
two_stage = fit_two_stage(eng, stage1.log_theta, kappa_max=2.0)
ph = fit_survival(eng, stage1.theta, kappa=0.0)
print("two-stage:", {k: np.round(v, 2) for k, v in two_stage.params.as_dict().items()})
print("LR test of kappa = 0:", kappa_lr_test(two_stage.loglik, ph.loglik))

# --- kappa: profile likelihood on the plan's grid plus a few more points ------------------------------
prof = profile_kappa(eng, stage1.theta, grid=[0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5])
print("kappa profile interval (95%):", np.round(profile_interval(prof), 3))

# --- joint fit (Schill's proposal), started from the two-stage solution --------------------------------
joint = fit_joint(eng, stage1.log_theta, state_counts(X[train]), lam=stage1.lam, penalty=stage1.penalty,
                  surv_init=two_stage.params, kappa_starts=(two_stage.params.kappa,))
print(f"joint: kappa = {joint.params.kappa:.3f}, survival log-lik = {joint.loglik:.2f} "
      f"(two-stage {two_stage.loglik:.2f})")

# --- held-out evaluation at 3 years -----------------------------------------------------------------
times = np.array([1.0, 2.0, 3.0])
for name, fit, theta in (("parametric PH (B3)", ph, stage1.theta), ("two-stage sMHN", two_stage, stage1.theta),
                         ("joint sMHN", joint, joint.log_theta[:-1])):
    S = predict_survival(theta, fit.params, X[test], times, baseline, Z=Z[test])
    c = uno_c(T[train], D[train], T[test], D[test], 1 - S[:, -1], tau=3.0)
    ibs = integrated_brier_score(T[train], D[train], T[test], D[test], S, times)
    ll = SurvivalEngine(data.subset(test), baseline).loglik(theta, fit.params)
    print(f"{name:20s} Uno C(3y) = {c:.3f}   IBS(1-3y) = {ibs:.4f}   held-out log-lik = {ll:.2f}")
