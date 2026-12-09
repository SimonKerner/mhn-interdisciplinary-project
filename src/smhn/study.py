"""WP3 simulation study (experiment design): a known truth, one replicate = simulate + fit, summaries.

The truth is calibrated to a real cohort *without reading any survival-model result* (gate G3: estimator
behaviour is known before real-data results are read):

* progression network: the stage-1 oMHN fitted to the cohort's genotypes (stage 1 is not part of any
  model comparison);
* baseline: crude death rates per stratum and piece (Phase 0), smoothed by a Poisson model with stratum and
  piece effects, and rescaled so that at kappa = 0 the expected rates match the crude ones;
* covariates and strata: rows of the cohort, resampled together;
* censoring: the cohort's reverse Kaplan-Meier;
* beta and gamma: fixed scenario values, not estimated from the cohort.

A replicate draws a cohort of size N with speed kappa from this truth, fits stage 1 (or uses the true
network: ``oracle_theta``), the model at kappa = 0 and with free kappa (likelihood-ratio test of
kappa = 0 on the boundary), optionally the kappa profile likelihood (interval and its coverage) and the
joint fit (network shift between joint and two-stage, check C2), and returns one flat record.
"""
from __future__ import annotations

import json
import math
import time as _time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .crosssection import split_log_theta, state_counts, state_distribution
from .generator import state_bits
from .survival import Baseline, SurvivalData, SurvivalEngine, SurvivalParams


@dataclass
class Truth:
    """Everything needed to simulate cohorts like a given real cohort."""

    name: str
    log_theta: np.ndarray                 # oMHN, (n + 1) x n
    params: SurvivalParams                # kappa is set per scenario (``at_kappa``)
    baseline: Baseline                    # cuts and strata of the simulation; its shape is the FITTED model's
    Z_pool: np.ndarray                    # covariate rows to resample (M x p)
    stratum_pool: np.ndarray              # stratum of the same rows (M,)
    censor_time: np.ndarray               # observed times and events of the real cohort, for the
    censor_event: np.ndarray              # reverse Kaplan-Meier censoring sampler
    event_names: tuple = ()
    covariate_names: tuple = ()
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.log_theta.shape[1]

    @property
    def theta(self) -> np.ndarray:
        return np.asarray(split_log_theta(self.log_theta)[0])

    def at_kappa(self, kappa: float) -> SurvivalParams:
        return replace(self.params, kappa=float(kappa))

    # ------------------------------------------------------------------ persistence (JSON)
    def to_dict(self) -> dict:
        return {"name": self.name, "log_theta": self.log_theta.tolist(), "params": self.params.as_dict(),
                "baseline": {"cuts": list(self.baseline.cuts), "n_strata": self.baseline.n_strata,
                             "shape": self.baseline.shape,
                             "interactions": [[list(st), list(pc)] for st, pc in self.baseline.interactions]},
                "Z_pool": self.Z_pool.tolist(), "stratum_pool": self.stratum_pool.tolist(),
                "censor_time": self.censor_time.tolist(), "censor_event": self.censor_event.tolist(),
                "event_names": list(self.event_names), "covariate_names": list(self.covariate_names),
                "info": self.info}

    @classmethod
    def from_dict(cls, d: dict) -> "Truth":
        p = d["params"]
        return cls(d["name"], np.asarray(d["log_theta"], float),
                   SurvivalParams(p["alpha"], p["beta"], p["gamma"], p["log_baseline"], p["kappa"]),
                   Baseline(tuple(d["baseline"]["cuts"]), d["baseline"]["n_strata"],
                            d["baseline"].get("shape", "stratified"),
                            tuple((tuple(st), tuple(pc)) for st, pc in d["baseline"].get("interactions", []))),
                   np.asarray(d["Z_pool"], float).reshape(len(d["stratum_pool"]), -1),
                   np.asarray(d["stratum_pool"], int), np.asarray(d["censor_time"], float),
                   np.asarray(d["censor_event"], int), tuple(d["event_names"]), tuple(d["covariate_names"]),
                   d.get("info", {}))

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path) -> "Truth":
        return cls.from_dict(json.loads(Path(path).read_text()))


def smoothed_rates(data: SurvivalData, baseline: Baseline) -> np.ndarray:
    """Death rates per stratum and piece (n_strata x n_pieces) from a Poisson model with stratum and piece
    effects (no interaction): a smooth version of the crude rates that is never 0 in sparse cells."""
    import statsmodels.api as sm

    from .phase0 import split_person_time

    sp = split_person_time(data.time, data.event, baseline.cuts)
    sp["stratum"] = data.stratum[sp["patient"].to_numpy()]
    X = pd.concat([pd.Series(1.0, index=sp.index, name="const"),
                   pd.get_dummies(sp["stratum"], prefix="s", drop_first=True, dtype=float),
                   pd.get_dummies(sp["piece"], prefix="m", drop_first=True, dtype=float)], axis=1)
    fit = sm.GLM(sp["death"], X, family=sm.families.Poisson(), offset=np.log(sp["exposure"])).fit()
    S, M = baseline.n_strata, baseline.n_pieces
    out = np.empty((S, M))
    for s in range(S):
        for m in range(M):
            v = fit.params["const"]
            v += fit.params.get(f"s_{s}", 0.0) if s > 0 else 0.0
            v += fit.params.get(f"m_{m}", 0.0) if m > 0 else 0.0
            out[s, m] = math.exp(v)
    return out


def _bin_types(w, p, n_bins: int = 512):
    """Merge patient types with nearly equal weight (bins of log w); returns (weights, shares)."""
    w, p = np.asarray(w, float), np.asarray(p, float)
    lw = np.log(w)
    if lw.max() - lw.min() < 1e-12:
        return np.array([w[0]]), np.array([p.sum()])
    b = np.minimum(((lw - lw.min()) / (lw.max() - lw.min()) * n_bins).astype(int), n_bins - 1)
    P = np.bincount(b, weights=p, minlength=n_bins)
    W = np.bincount(b, weights=p * w, minlength=n_bins)
    keep = P > 0
    return W[keep] / P[keep], P[keep]


def baseline_levels(rates, cuts, weights, probs, *, censor_surv=None, t_end: float | None = None,
                    dt: float = 0.02) -> np.ndarray:
    """Log baseline level of every piece such that the crude death rate (deaths / person-time) of a
    heterogeneous population equals ``rates[m]`` in every piece, at kappa = 0.

    weights : relative death rate exp(beta^T x + gamma^T z) of every patient type; probs: their shares.
    Patients with a high rate die first, so the at-risk population becomes healthier over time; matching the
    rate at diagnosis only (dividing by E[weights]) would make every later piece too low. Pieces are solved
    in order (one root per piece).

    Without censoring the crude counts are exact: deaths A_j (1 - e^{-r w_j h}) and exposure
    A_j (1 - e^{-r w_j h}) / (r w_j), A_j the share alive at the start of a piece of width h. With
    ``censor_surv`` (G(t) = P(C > t), e.g. ``metrics.CensoringKM`` of the real cohort) the crude rates are those
    observed under the same censoring, which matters in long pieces where the population changes: pieces are
    split into steps of ``dt`` with G constant within a step; the open last piece ends at ``t_end``.
    """
    from scipy.optimize import brentq

    w = np.asarray(weights, float)
    A = np.asarray(probs, float).copy()
    cuts = np.asarray(cuts, float)
    if censor_surv is not None:
        if t_end is None:
            raise ValueError("t_end is needed with censoring")
        ends = np.r_[cuts[1:], max(float(t_end), cuts[-1] + dt)]
    else:
        ends = np.r_[cuts[1:], np.inf]
    out = np.empty(len(cuts))
    for m, (a, b) in enumerate(zip(cuts, ends)):
        target = float(rates[m])
        lo, hi = math.log(target / w.max()) - 1e-9, math.log(target / w.min()) + 1e-9
        if censor_surv is None and np.isinf(b):          # open piece: deaths / exposure = r sum(A) / sum(A / w)
            out[m] = math.log(target * np.sum(A / w) / np.sum(A))
            continue
        if censor_surv is None:
            steps, G = np.array([b - a]), np.ones(1)
        else:
            k = max(1, int(math.ceil((b - a) / dt - 1e-9)))
            edges = np.linspace(a, b, k + 1)
            steps = np.diff(edges)
            G = np.asarray(censor_surv(edges[:-1] + steps / 2), float)
            if G.sum() <= 0:                               # nobody followed here: no censoring weights
                G = np.ones_like(G)
        # survival to the start of every step, per type, as a function of r: exp(-r w (t_k - a))
        offs = np.r_[0.0, np.cumsum(steps)[:-1]]

        def gap(log_r):
            rw = np.exp(log_r) * w                       # (J,)
            S0 = np.exp(-np.outer(rw, offs))             # (J, K)
            d = -np.expm1(-np.outer(rw, steps))          # (J, K)
            deaths = (A[:, None] * S0 * d * G[None, :]).sum()
            expo = (A[:, None] * S0 * d / rw[:, None] * G[None, :]).sum()
            return math.log(deaths) - math.log(expo) - math.log(target)

        r = math.exp(brentq(gap, lo, hi, xtol=1e-12))
        if np.isfinite(b):
            A = A * np.exp(-r * w * (b - a))
        out[m] = math.log(r)
    return out


def calibrate_truth(name: str, data: SurvivalData, log_theta, baseline: Baseline, beta, gamma,
                    info: dict | None = None) -> Truth:
    """Truth for simulations like ``data`` (see the module docstring).

    The death rate of a simulated patient is exp(level[s, m]) * exp(beta^T x + gamma^T z), with the levels
    chosen by ``baseline_levels`` so that at kappa = 0, under the cohort's own censoring, the crude rate of
    every stratum and piece equals the smoothed crude rate of the real cohort. Patient types: genotypes with
    the network's own distribution at diagnosis x covariate rows of the cohort in that stratum.
    """
    from .metrics import CensoringKM

    G = CensoringKM(data.time, data.event)
    lt = np.asarray(log_theta, float)
    n = lt.shape[1]
    beta = np.asarray(beta, float).reshape(n)
    gamma = np.asarray(gamma, float).reshape(data.p)
    rates = smoothed_rates(data, baseline)
    px = np.clip(np.asarray(state_distribution(lt)), 0.0, None)
    px = px / px.sum()
    wx = np.exp(state_bits(n) @ beta)
    ez = np.exp(data.Z @ gamma)
    level = np.empty((baseline.n_strata, baseline.n_pieces))
    for s in range(baseline.n_strata):
        zs = ez[data.stratum == s] if np.any(data.stratum == s) else ez
        w = (wx[:, None] * zs[None, :]).ravel()
        p = (px[:, None] * np.full(len(zs), 1.0 / len(zs))[None, :]).ravel()
        wb, pb = _bin_types(w[p > 0], p[p > 0])
        level[s] = baseline_levels(rates[s], baseline.cuts, wb, pb, censor_surv=G, t_end=float(data.time.max()))
    alpha = float(level[0, 0])
    params = SurvivalParams(alpha, beta, gamma, level - alpha, 0.0)
    return Truth(name, lt, params, baseline, data.Z.copy(), data.stratum.copy(), data.time.copy(),
                 data.event.copy(), tuple(data.event_names or ()), tuple(data.covariate_names or ()),
                 {**(info or {}), "smoothed_rates": rates.tolist(), "E_exp_beta_x": float(px @ wx)})


def simulate_cohort(truth: Truth, N: int, kappa: float, rng: np.random.Generator, *,
                    frailty_var: float = 0.0) -> SurvivalData:
    """One simulated cohort of N patients from ``truth`` at speed kappa."""
    from .simulate import reverse_km_sampler, sample_genotypes, simulate_survival

    X = sample_genotypes(truth.log_theta, N, rng)
    rows = rng.integers(0, len(truth.stratum_pool), N)
    Z, st = truth.Z_pool[rows], truth.stratum_pool[rows]
    C = reverse_km_sampler(truth.censor_time, truth.censor_event)(N, rng)
    T, D, _ = simulate_survival(X, truth.theta, truth.at_kappa(kappa), truth.baseline, rng, Z=Z, stratum=st,
                                censor_times=C, frailty_var=frailty_var)
    T = np.maximum(T, 1e-6)                                  # a censoring draw of exactly 0 is not allowed
    return SurvivalData(X, T, D, Z, st, truth.event_names, truth.covariate_names)


def _params_record(prefix: str, p: SurvivalParams) -> dict:
    return {f"{prefix}_alpha": p.alpha, f"{prefix}_beta": p.beta.tolist(), f"{prefix}_gamma": p.gamma.tolist(),
            f"{prefix}_kappa": p.kappa}


def run_replicate(truth: Truth, N: int, kappa: float, seed: int, *, frailty_var: float = 0.0,
                  oracle_theta: bool = False, stage1_penalty: str = "SYM_SPARSE", stage1_lam: float | None = None,
                  fit_baseline: Baseline | None = None, kappa_max: float = 2.0, kappa_starts=(0.1, 0.5),
                  profile_grid=None, joint: bool = False, joint_maxiter: int = 3000, chunk_size: int = 64,
                  fit_tol=(1e-4, 1e-8), free_fit: bool = True, log=None) -> dict:
    """Simulate one cohort and fit it; returns a flat record (JSON-serializable).

    fit_baseline : baseline of the fitted model (default: the true cuts and strata). A constant baseline
                   here is the misspecification scenario of the plan (rising hazard absorbed by kappa).
    profile_grid : kappa values for the profile likelihood (None: no profile). The free-kappa fit is added to
                   the grid before the interval is computed. Only needed for the interval's limits and width:
                   whether it covers the true kappa is decided by one fit at the true kappa (test inversion,
                   ``kappa_covered``), which is exact and done in every replicate.
    joint        : also fit the joint model, started from the two-stage solution (at most ``joint_maxiter``
                   L-BFGS-B iterations; ``converged_joint`` and ``joint_n_eval`` say whether that was enough).
    fit_tol      : (gtol, ftol) of the two-stage fits. Looser than the library default (1e-5, 1e-10): on two
                   pilot replicates kappa-hat agreed to 1e-4 and the LR statistic to 4 decimals, with 20 %
                   fewer evaluations. The joint fit keeps its defaults.
    free_fit     : False: only the kappa = 0 fit and the score test (``p_score``), no free-kappa fit, LR test,
                   coverage, profile or joint fit. Seconds instead of minutes; for the size of the score test.
    log          : optional callable(str), called at the start and end of every step (progress of long runs).
    """
    from .fit import fit_joint, fit_survival, kappa_lr_test, kappa_score_test, profile_interval, profile_kappa
    from .progression import fit_progression

    def note(msg):
        if log is not None:
            log(f"N={N} kappa={kappa:g} seed={seed} {msg} [{(_time.perf_counter() - t_start) / 60:.1f} min]")

    t_start = _time.perf_counter()
    rng = np.random.default_rng(seed)
    data = simulate_cohort(truth, N, kappa, rng, frailty_var=frailty_var)
    rec = {"truth": truth.name, "N": N, "kappa_true": float(kappa), "seed": int(seed),
           "frailty_var": float(frailty_var), "oracle_theta": bool(oracle_theta), "deaths": int(data.event.sum()),
           "beta_true": truth.params.beta.tolist(), "gamma_true": truth.params.gamma.tolist()}
    timing = {}

    note("start (stage 1)")
    t0 = _time.perf_counter()
    if oracle_theta:
        log_theta, lam = truth.log_theta, None
    else:
        st1 = fit_progression(data.X, kind="oMHN", penalty=stage1_penalty,
                              lam=stage1_lam if stage1_lam is not None else 1.0 / N)
        log_theta, lam = st1.log_theta, st1.lam
    theta = np.asarray(split_log_theta(log_theta)[0])
    timing["stage1"] = _time.perf_counter() - t0
    rec["theta_error_max"] = float(np.abs(theta - truth.theta).max())

    bl = fit_baseline if fit_baseline is not None else truth.baseline
    if fit_baseline is not None and fit_baseline.n_strata == 1:
        data = replace(data, stratum=np.zeros(N, dtype=int))
    eng = SurvivalEngine(data, bl, chunk_size=chunk_size)

    note("fit kappa = 0")
    t0 = _time.perf_counter()
    tol = {"gtol": fit_tol[0], "ftol": fit_tol[1]}
    null = fit_survival(eng, theta, kappa=0.0, **tol)
    timing["fit_kappa0"] = _time.perf_counter() - t0
    rec.update(_params_record("ph", null.params))
    rec.update({"ll_kappa0": null.loglik, "converged_kappa0": null.converged})

    note("score test")
    t0 = _time.perf_counter()
    sc = kappa_score_test(eng, theta, null.params)
    timing["score"] = _time.perf_counter() - t0
    rec.update({"score": sc["score"], "score_info": sc["score_info"], "score_info_obs": sc["score_info_obs"],
                "score_z": sc["score_z"], "p_score": sc["p_value"], "p_score_obs": sc["p_value_obs"]})
    if not free_fit:
        timing["total"] = _time.perf_counter() - t_start
        rec.update({"timing": timing, "n_eval": {"kappa0": sum(st["n_eval"] for st in null.starts)}})
        note("done")
        return rec

    note(f"fit free kappa ({len(kappa_starts)} starts)")
    t0 = _time.perf_counter()
    free = fit_survival(eng, theta, kappa_max=kappa_max, kappa_starts=kappa_starts, init=null.params, **tol)
    timing["fit_free"] = _time.perf_counter() - t0
    n_eval = {"kappa0": sum(st["n_eval"] for st in null.starts), "free": sum(st["n_eval"] for st in free.starts)}
    if free.loglik < null.loglik:                        # kappa = 0 is inside the free model: keep the better
        free = replace(free, params=null.params, loglik=null.loglik, objective=null.objective)
    ll_free = free.loglik
    test = kappa_lr_test(ll_free, null.loglik)
    rec.update(_params_record("ts", free.params))
    rec.update({"ll_free": ll_free, "lr": test["lr"], "p_kappa": test["p_value"],
                "kappa_at_bound": bool(free.params.kappa <= 1e-6), "converged_free": free.converged,
                "free_starts": free.starts})

    # coverage of the profile-likelihood interval by test inversion: the true kappa is inside the 95 % interval
    # {kappa : 2 (ll_free - l_p(kappa)) <= chi2_1(0.95)} iff the profile at the true kappa is above the cut. One
    # fit at the true kappa instead of a grid. The method's own maximum (ll_free) is the reference; a better
    # fit at the truth only flags an optimizer miss (it is not fed back: real data have no true kappa).
    if kappa > 0:
        # two starts, from the free fit and from the kappa = 0 fit, keep the better: started only from a free fit
        # far from the truth (kappa-hat at the bound 2, truth 0.25-0.5) the fixed-kappa fit can stop in a poor
        # local optimum, 11-21 log-likelihood units low (3 of 90 kappa > 0 replicates at N = 500, finding 8)
        note("fit at the true kappa (coverage, 2 starts)")
        t0 = _time.perf_counter()
        fits = [fit_survival(eng, theta, kappa=kappa, init=start, **tol) for start in (free.params, null.params)]
        at_truth = max(fits, key=lambda f: f.loglik)
        timing["fit_truth"] = _time.perf_counter() - t0
        n_eval["truth"] = sum(st["n_eval"] for f in fits for st in f.starts)
        ll_truth = at_truth.loglik
        rec["ll_at_truth_starts"] = [f.loglik for f in fits]
    else:
        ll_truth = null.loglik
    lr_truth = 2.0 * (ll_free - ll_truth)
    rec.update({"ll_at_truth": ll_truth, "lr_at_truth": lr_truth,
                "kappa_covered": bool(lr_truth <= chi2.ppf(0.95, 1)),
                "truth_fit_better": bool(ll_truth > ll_free + 1e-6)})

    if profile_grid is not None:
        note(f"profile ({len(profile_grid)} points)")
        t0 = _time.perf_counter()
        prof = profile_kappa(eng, theta, grid=profile_grid, init=null.params, **tol)
        prof = pd.concat([prof, pd.DataFrame([{"kappa": free.params.kappa, "loglik": ll_free,
                                               "objective": free.objective, "converged": free.converged}])])
        prof = prof.sort_values("kappa").drop_duplicates("kappa").reset_index(drop=True)
        lo, hi = profile_interval(prof)
        timing["profile"] = _time.perf_counter() - t0
        rec.update({"kappa_lo": lo, "kappa_hi": hi, "kappa_covered_grid": bool(lo <= kappa <= hi),
                    "interval_open_upper": bool(hi >= prof["kappa"].max() - 1e-12),
                    "profile": prof[["kappa", "loglik"]].to_dict(orient="list")})

    if joint and not oracle_theta:
        note("joint fit")
        t0 = _time.perf_counter()
        jt = fit_joint(eng, log_theta, state_counts(data.X), lam=lam, penalty=stage1_penalty, surv_init=free.params,
                       kappa_max=kappa_max, kappa_starts=(free.params.kappa,), maxiter=joint_maxiter)
        timing["fit_joint"] = _time.perf_counter() - t0
        n_eval["joint"] = sum(st["n_eval"] for st in jt.starts)
        rec["joint_message"] = jt.starts[0].get("message", "")
        th_j = np.asarray(split_log_theta(jt.log_theta)[0])
        rec.update(_params_record("jt", jt.params))
        rec.update({"ll_joint": jt.loglik, "converged_joint": jt.converged,
                    "network_shift_max": float(np.abs(th_j - theta).max()),
                    "network_shift_fro": float(np.linalg.norm(th_j - theta))})

    timing["total"] = _time.perf_counter() - t_start
    rec["timing"] = timing
    rec["n_eval"] = n_eval
    note("done")
    return rec


# --------------------------------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------------------------------
def summarize(records: list[dict], level: float = 0.05) -> pd.DataFrame:
    """One row per (truth, N, kappa_true, frailty_var, oracle_theta): rejection rate of kappa = 0 by the LR
    test and by the score test (type-I error at kappa = 0, power otherwise) with their Monte-Carlo SEs, share
    of fits at the bound kappa = 0, kappa estimates, beta bias / RMSE of the free-kappa fit (averaged over
    events, and the worst event) and of the kappa = 0 fit, coverage of the 95 % profile interval (test
    inversion; from the grid where a profile was run), optimizer misses and the joint network shift.
    Score-only records (``free_fit=False``) fill the score and kappa = 0 columns only.

    Records of different studies with the same (truth, N, kappa, frailty) share their simulated cohorts
    (common random numbers), so compare methods on matched replicates, not by these marginal rows alone."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    keys = ["truth", "N", "kappa_true", "frailty_var", "oracle_theta"]

    def rate(x):
        x = x.dropna().astype(float)
        r = float((x < level).mean()) if len(x) else float("nan")
        return r, math.sqrt(max(r * (1 - r), 1e-12) / len(x)) if len(x) else float("nan")

    def beta_err(g, prefix):
        g = g[g[f"{prefix}_beta"].notna()] if f"{prefix}_beta" in g else g.iloc[:0]
        if not len(g):
            return float("nan"), float("nan"), float("nan")
        err = np.vstack(g[f"{prefix}_beta"].to_numpy()) - np.vstack(g["beta_true"].to_numpy())
        rmse = np.sqrt((err ** 2).mean(axis=0))
        return float(np.abs(err.mean(axis=0)).max()), float(rmse.mean()), float(rmse.max())

    rows = []
    for k, g in df.groupby(keys, sort=True):
        R = len(g)
        row = dict(zip(keys, k))
        row.update({"reps": R, "deaths_mean": float(g["deaths"].mean()),
                    "minutes_mean": float(g["timing"].map(lambda t: t["total"]).mean() / 60.0)})
        if "p_kappa" in g and g["p_kappa"].notna().any():
            gf = g[g["p_kappa"].notna()]
            rej, se = rate(gf["p_kappa"])
            bias_max, rmse_mean, rmse_max = beta_err(gf, "ts")
            row.update({
                "reject_rate": rej, "reject_mcse": se,
                "kappa_at_bound": float(gf["kappa_at_bound"].astype(bool).mean()),
                "kappa_hat_mean": float(gf["ts_kappa"].mean()), "kappa_hat_median": float(gf["ts_kappa"].median()),
                "kappa_hat_mean_mcse": float(gf["ts_kappa"].std(ddof=1) / math.sqrt(len(gf))) if len(gf) > 1
                else float("nan"),
                "beta_bias_mean": float((np.vstack(gf["ts_beta"].to_numpy())
                                         - np.vstack(gf["beta_true"].to_numpy())).mean()),
                "beta_rmse_mean": rmse_mean, "beta_rmse_max": rmse_max, "beta_bias_max_abs": bias_max,
                "converged_free": float(gf["converged_free"].astype(bool).mean()),
            })
        if "p_score" in g and g["p_score"].notna().any():
            rej, se = rate(g["p_score"])
            row.update({"score_reps": int(g["p_score"].notna().sum()), "reject_rate_score": rej,
                        "reject_score_mcse": se})
            if "score_info_obs" in g:
                # observed-information version; its curvature is <= 0 (no test) in the share given
                obs = g[g["p_score"].notna()]
                row.update({"reject_rate_score_obs": float((obs["p_score_obs"].fillna(1.0) < level).mean()),
                            "score_info_obs_nonpos": float((obs["score_info_obs"] <= 0).mean())})
        _, ph_rmse_mean, ph_rmse_max = beta_err(g, "ph")
        row.update({"beta_rmse_ph_mean": ph_rmse_mean, "beta_rmse_ph_max": ph_rmse_max})
        if "kappa_covered" in g and g["kappa_covered"].notna().any():
            gc = g[g["kappa_covered"].notna()]
            cov = float(gc["kappa_covered"].astype(bool).mean())
            row.update({"coverage": cov, "coverage_mcse": math.sqrt(max(cov * (1 - cov), 1e-12) / len(gc))})
        if "truth_fit_better" in g and g["truth_fit_better"].notna().any():
            row["optimizer_miss"] = float(g["truth_fit_better"].dropna().astype(bool).mean())
        if "kappa_hi" in g and g["kappa_hi"].notna().any():
            gp = g[g["kappa_hi"].notna()]
            row.update({"profile_reps": len(gp), "kappa_hi_median": float(gp["kappa_hi"].median()),
                        "interval_open_upper": float(gp["interval_open_upper"].astype(bool).mean())})
        if "network_shift_max" in g and g["network_shift_max"].notna().any():
            gj = g[g["network_shift_max"].notna()]
            row.update({"joint_reps": len(gj), "network_shift_max_median": float(gj["network_shift_max"].median()),
                        "jt_kappa_mean": float(gj["jt_kappa"].mean()),
                        "ll_joint_minus_ts_mean": float((gj["ll_joint"] - gj["ll_free"]).mean())})
        rows.append(row)
    return pd.DataFrame(rows)
