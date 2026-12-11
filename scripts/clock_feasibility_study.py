"""Can the clock be learned once dated repeat genotypes are available? A simulation study (11 Dec 2026).

    python scripts/clock_feasibility_study.py run <arm> [--reps R] [--workers W]
    python scripts/clock_feasibility_study.py summary      # summary.csv
    python scripts/clock_feasibility_study.py tables       # tables.md (markdown, per arm)

Truth: the calibrated TCGA-LUAD network (results/wp3/truth_tcga_luad.json; 10 events, SYM_SPARSE oMHN) and its
death row. Each patient starts at a genotype drawn from the oMHN cross-section at diagnosis; the genotype then
progresses at kappa * Q_theta (calendar years) and a second genotype is taken s ~ U(0.5, 2) years later
(the MSK primary-metastasis pairs are a median 11.9 months apart). The estimators use smhn.timed.

Arms (each a set of cells; <out>/<arm>.jsonl, resumable):
  core       kappa in {0.05, 0.1, 0.25} x pairs in {15, 50, 150}; exact genotypes; network known.
  misclass   15 % false negatives, 0.5 % false positives in the second genotype; modelled vs ignored
             (naive: union of both samples, no error model); likelihood-ratio test of kappa = 0.
  death      the second genotype exists only for patients alive at s; likelihood conditioned on being alive
             vs ignoring death; LUAD's death row, and a stress test (10 x the death rate, 3 x beta).
  triggered  the second sample is taken at a state-dependent rate r(x) = r0 exp(rho beta^T x) within 3 years
             (high-risk tumours biopsied sooner), rho in {0.8, 3}; naive fixed-time likelihood on the sampled
             patients vs the observation-event likelihood that estimates (kappa, r0, rho).
  speeds     ten event-specific speeds kappa_i (Schill's treatment edges) from 150 pairs.
  stage1     network estimated from a simulated cross-section (2,000 tumours, SYM_SPARSE oMHN) instead of
             known; the true post-diagnosis dynamics move in the oMHN's gauge (delta = 0) or in the equivalent
             cMHN's (delta = -omega). Estimators: kappa alone in either gauge, (kappa, delta) jointly; scored by
             the gauge-invariant expected number of new events within one year; LR tests of each gauge.

Reported per cell: mean and median of the estimate, bias, RMSE, coverage of the 95 % interval (profile
likelihood for one parameter, Wald on the log scale for several).
"""
from __future__ import annotations

import argparse
import functools
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/clock/feasibility"
CHI2_95 = 3.841458820694124
KMIN, KMAX = 1e-5, 5.0


# ----------------------------------------------------------------------------------------------- truth
@functools.lru_cache(maxsize=1)
def load_truth():
    """cached per process: the cross-section of the oMHN costs about a second; the dict is never modified."""
    from smhn.crosssection import state_distribution
    from smhn.generator import state_bits
    from smhn.timed import event_generators
    d = json.loads((ROOT / "results/wp3/truth_tcga_luad.json").read_text())
    LT = np.array(d["log_theta"])
    p = d["params"]
    n = LT.shape[1]
    pD = np.clip(np.asarray(state_distribution(LT)), 0, None)
    pD = pD / pD.sum()
    beta = np.array(p["beta"])
    LB = np.array(p["log_baseline"])
    base = float(np.exp(LB[0, :3]).mean())                            # stage I, first two years, typical
    return {"LT": LT, "theta": LT[:-1], "omega": LT[-1], "n": n, "pD": pD, "beta": beta, "alpha": p["alpha"],
            "base": base, "death": np.exp(p["alpha"] + state_bits(n) @ beta) * base,
            "Qi": event_generators(LT[:-1]), "names": d["event_names"]}


def death_rates(T, cell):
    """per-genotype death rate per year: LUAD's death row, optionally made more lethal (stress test)."""
    from smhn.generator import state_bits
    sc, bs = cell.get("death_scale", 1.0), cell.get("beta_scale", 1.0)
    return sc * T["base"] * np.exp(T["alpha"] + bs * (state_bits(T["n"]) @ T["beta"]))


def seed_for(*key):
    return int(np.random.SeedSequence([zlib.crc32("|".join(map(str, key)).encode())]).generate_state(1)[0])


def draw_x0(T, N, rng):
    from smhn.generator import state_bits
    return state_bits(T["n"])[rng.choice(len(T["pD"]), size=N, p=T["pD"])].astype(int)


# ----------------------------------------------------------------------------------------------- estimators
def fit_kappa_profile(nll):
    """1-D MLE of kappa on the log scale in [KMIN, KMAX] and its 95 % profile-likelihood interval."""
    lo_b, hi_b = np.log(KMIN), np.log(KMAX)
    res = minimize_scalar(nll, bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-6})
    lk, best = float(res.x), float(res.fun)
    for edge in (lo_b, hi_b):                                         # the optimum may sit at a bound
        v = nll(edge)
        if v < best:
            lk, best = edge, v
    g = lambda x: 2 * (nll(x) - best) - CHI2_95
    lo = 0.0 if g(lo_b) <= 0 else float(np.exp(brentq(g, lo_b, lk, xtol=1e-6)))
    hi = KMAX if g(hi_b) <= 0 else float(np.exp(brentq(g, lk, hi_b, xtol=1e-6)))
    return float(np.exp(lk)), lo, hi


BIG = 1e12


def guarded(f):
    """objective wrapper: an evaluation that smhn.timed refuses as far too stiff for the data's times (an
    optimiser probing absurd parameters) returns a huge value, so the line search backs off."""
    def g(z):
        try:
            return f(z)
        except FloatingPointError:
            return BIG
    return g


def guarded_fg(fg):
    def g(z):
        try:
            return fg(z)
        except FloatingPointError:
            return BIG, 1e6 * np.sign(z)
    return g


def num_hessian(f, z, h=1e-3):
    p = len(z)
    H = np.empty((p, p))
    f0 = f(z)
    for i in range(p):
        ei = np.zeros(p)
        ei[i] = h
        H[i, i] = (f(z + ei) - 2 * f0 + f(z - ei)) / h**2
        for j in range(i):
            ej = np.zeros(p)
            ej[j] = h
            H[i, j] = H[j, i] = (f(z + ei + ej) - f(z + ei - ej) - f(z - ei + ej) + f(z - ei - ej)) / (4 * h * h)
    return H


def wald(fun_grad, z_hat, h=1e-4):
    """observed information by central differences of the analytic gradient; returns standard errors."""
    p = len(z_hat)
    H = np.empty((p, p))
    for k in range(p):
        e = np.zeros(p)
        e[k] = h
        H[:, k] = (fun_grad(z_hat + e)[1] - fun_grad(z_hat - e)[1]) / (2 * h)
    H = (H + H.T) / 2
    try:
        cov = np.linalg.inv(H)
        return np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        return np.full(p, np.nan)


def expected_new_events_1y(G_dense, pD, n):
    """gauge-invariant score: E[number of new events within 1 year | x0] for every x0, weighted by p_D."""
    import scipy.linalg as sla
    from smhn.generator import state_bits
    E = sla.expm(G_dense)
    cnt = state_bits(n).sum(1)
    return (cnt @ E) - cnt                                            # per starting state


# ----------------------------------------------------------------------------------------------- one replicate
def replicate(arm, cell, rep):
    import warnings
    warnings.simplefilter("ignore")
    from smhn.generator import state_bits
    from smhn.timed import (TimedData, calendar_generator, loglik_fixed_times, loglik_triggered,
                            simulate_timed)
    T = load_truth()
    n, Qi = T["n"], T["Qi"]
    rng = np.random.default_rng(seed_for(arm, json.dumps(cell, sort_keys=True), rep))
    kappa, N = cell["kappa"], cell["pairs"]
    rec = {"arm": arm, **cell, "rep": rep}
    t0 = time.time()

    if arm in ("core", "misclass", "death", "speeds", "stage1"):
        x0 = draw_x0(T, N, rng)
        s = rng.uniform(0.5, 2.0, N)
        fn, fp = (0.15, 0.005) if arm == "misclass" else (0.0, 0.0)
        death = death_rates(T, cell) if arm == "death" else None
        # the post-diagnosis calendar dynamics are kappa * Q_theta E_delta; the cross-section cannot tell delta
        # (theorem T8): 'omhn' means delta = 0 in the oMHN's gauge, 'cmhn' means delta = -omega
        delta_true = -T["omega"] if cell.get("truth_gauge") == "cmhn" else None
        data, _ = simulate_timed(T["theta"], kappa, x0, rng, delta=delta_true, times=s, death=death, fn=fn, fp=fp)
        rec["sampled"] = int(data.sampled.sum())
        rec["new_events_seen"] = int(((data.y.astype(int) - data.x0.astype(int)) > 0)[data.sampled].sum())

    if arm == "core":
        nll = guarded(lambda lk: -loglik_fixed_times(data, Qi, np.exp(lk), grad=())[0])
        rec["est"], rec["lo"], rec["hi"] = fit_kappa_profile(nll)
        rec["reject_kappa0"] = bool(rec["new_events_seen"] > 0)        # exact genotypes: one new event suffices

    elif arm == "misclass":
        nll = guarded(lambda lk: -loglik_fixed_times(data, Qi, np.exp(lk), fn=0.15, fp=0.005, grad=())[0])
        rec["est"], rec["lo"], rec["hi"] = fit_kappa_profile(nll)
        lr0 = 2 * (-loglik_fixed_times(data, Qi, 0.0, fn=0.15, fp=0.005, grad=())[0] - nll(np.log(rec["est"])))
        rec["lr_kappa0"] = float(lr0)
        rec["reject_kappa0"] = bool(lr0 > 2.705543454095404)           # boundary: 50:50 mixture of chi2_0, chi2_1
        naive = TimedData(data.x0, data.s, np.maximum(data.y, data.x0))
        nll0 = guarded(lambda lk: -loglik_fixed_times(naive, Qi, np.exp(lk), grad=())[0])
        rec["est_naive"], rec["lo_naive"], rec["hi_naive"] = fit_kappa_profile(nll0)

    elif arm == "death":
        nll = guarded(lambda lk: -loglik_fixed_times(data, Qi, np.exp(lk), death=death, grad=())[0])
        rec["est"], rec["lo"], rec["hi"] = fit_kappa_profile(nll)
        nll0 = guarded(lambda lk: -loglik_fixed_times(data, Qi, np.exp(lk), grad=())[0])
        rec["est_naive"], rec["lo_naive"], rec["hi_naive"] = fit_kappa_profile(nll0)

    elif arm == "triggered":
        rho_true, W = cell["rho"], 3.0
        log_r0 = np.log(cell.get("r0", 0.3))
        x0 = draw_x0(T, N, rng)
        data, _ = simulate_timed(T["theta"], kappa, x0, rng, sampling=(log_r0, rho_true * T["beta"]), window=W)
        rec["sampled"] = int(data.sampled.sum())
        sub = TimedData(data.x0[data.sampled], data.s[data.sampled], data.y[data.sampled])
        nll0 = guarded(lambda lk: -loglik_fixed_times(sub, Qi, np.exp(lk), grad=())[0])
        rec["est_naive"], rec["lo_naive"], rec["hi_naive"] = fit_kappa_profile(nll0)
        nll3 = guarded(lambda z: -loglik_triggered(data, Qi, np.exp(z[0]), z[1], z[2] * T["beta"]))
        crude_r0 = data.sampled.sum() / np.where(data.sampled, data.s, W).sum()     # events per person-year
        r = minimize(nll3, np.array([np.log(0.05), np.log(crude_r0), 0.0]), method="L-BFGS-B",
                     bounds=[(np.log(KMIN), np.log(KMAX)), (-6, 2), (-4, 8)])
        se = np.sqrt(np.clip(np.diag(np.linalg.inv(num_hessian(nll3, r.x))), 0, None))
        rec.update(est=float(np.exp(r.x[0])), lo=float(np.exp(r.x[0] - 1.96 * se[0])),
                   hi=float(np.exp(r.x[0] + 1.96 * se[0])), rho_hat=float(r.x[2]), rho_se=float(se[2]),
                   r0_hat=float(np.exp(r.x[1])), converged=bool(r.success))

    elif arm == "speeds":
        def fg(z):                                                    # z = log kappa_i, common factor 1
            v, gr = loglik_fixed_times(data, Qi, 1.0, tau=z, grad=("tau",))
            return -v, -gr["tau"]
        fg = guarded_fg(fg)
        r = minimize(fg, np.full(n, np.log(0.15)), jac=True, method="L-BFGS-B",
                     bounds=[(np.log(KMIN), np.log(KMAX))] * n)
        se = wald(fg, r.x)
        rec["est_i"] = np.exp(r.x).tolist()
        rec["lo_i"] = np.exp(r.x - 1.96 * se).tolist()
        rec["hi_i"] = np.exp(r.x + 1.96 * se).tolist()
        rec["est"] = float(np.exp(np.mean(r.x)))

    elif arm == "stage1":
        import scipy.linalg as sla
        from smhn.progression import fit_progression
        Ncs = cell.get("cross_section", 2000)
        Xcs = draw_x0(T, Ncs, rng)
        fit = fit_progression(Xcs, kind="oMHN", penalty="SYM_SPARSE", lam=1.0 / Ncs, maxit=5000)
        th_hat, om_hat = fit.theta, fit.omega
        G_true = calendar_generator(Qi, kappa, delta=delta_true).toarray()
        m_true = expected_new_events_1y(G_true, T["pD"], n)
        rec["true_new_events_1y"] = float(T["pD"] @ m_true)
        th_c = th_hat - np.tile(om_hat, (n, 1)) * (1 - np.eye(n))     # cMHN-equivalent network (delta = -omega)
        from smhn.timed import event_generators
        for tag, th in (("omhn", th_hat), ("cmhn", th_c)):
            Qh = event_generators(th)
            nll = guarded(lambda lk: -loglik_fixed_times(data, Qh, np.exp(lk), grad=())[0])
            k1, lo1, hi1 = fit_kappa_profile(nll)

            def fg(z):
                v, gr = loglik_fixed_times(data, Qh, np.exp(z[0]), delta=z[1:], grad=("kappa", "delta"))
                return -v, -np.r_[gr["kappa"], gr["delta"]]
            r = minimize(guarded_fg(fg), np.r_[np.log(max(k1, 1e-3)), np.zeros(n)], jac=True, method="L-BFGS-B",
                         bounds=[(np.log(KMIN), np.log(KMAX))] + [(-3, 3)] * n)
            dh = r.x[1:]
            rec[f"{tag}_ll_kappa_only"] = float(-nll(np.log(k1)))
            rec[f"{tag}_ll_kappa_delta"] = float(-r.fun)
            G1 = k1 * calendar_generator(Qh, 1.0).toarray()
            G2 = calendar_generator(Qh, np.exp(r.x[0]), delta=dh).toarray()
            for lab, G in (("kappa_only", G1), ("kappa_delta", G2)):
                m = expected_new_events_1y(G, T["pD"], n)
                rec[f"{tag}_{lab}_new_events_1y"] = float(T["pD"] @ m)
                rec[f"{tag}_{lab}_mean_abs_err"] = float(T["pD"] @ np.abs(m - m_true))
            rec[f"{tag}_kappa_only"] = k1
            rec[f"{tag}_kappa_delta"] = float(np.exp(r.x[0]))
            rec[f"{tag}_delta_hat"] = dh.tolist()
        rec["omega_hat"] = om_hat.tolist()
        rec["est"] = rec["omhn_kappa_only"]
        ll_full = max(rec["omhn_ll_kappa_delta"], rec["cmhn_ll_kappa_delta"])   # the same model in both gauges
        for tag in ("omhn", "cmhn"):                                   # LR test of delta = 0 in that gauge
            rec[f"lr_{tag}_gauge"] = float(2 * (ll_full - rec[f"{tag}_ll_kappa_only"]))
            rec[f"reject_{tag}_gauge"] = bool(rec[f"lr_{tag}_gauge"] > 18.307038053275146)   # chi2_10, 95 %

    rec["seconds"] = time.time() - t0
    return rec


# ----------------------------------------------------------------------------------------------- arms
ARMS = {
    "core": [dict(kappa=k, pairs=N) for k in (0.05, 0.1, 0.25) for N in (15, 50, 150)],
    "misclass": [dict(kappa=k, pairs=N) for k in (0.1,) for N in (50, 150)],
    "death": [dict(kappa=0.1, pairs=150, death_scale=1.0, beta_scale=1.0),
              dict(kappa=0.1, pairs=150, death_scale=10.0, beta_scale=3.0)],
    "triggered": [dict(kappa=0.1, pairs=150, r0=0.3, rho=r) for r in (0.8, 3.0)],
    "speeds": [dict(kappa=0.1, pairs=150)],
    "stage1": [dict(kappa=0.1, pairs=150, cross_section=2000, truth_gauge=g) for g in ("omhn", "cmhn")],
}


def cmd_run(arm, reps, workers, outdir):
    import os
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")                                  # one thread per worker
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{arm}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((json.dumps({k: r[k] for k in ARMS[arm][0]}, sort_keys=True), r["rep"]))
    jobs = [(arm, c, r) for c in ARMS[arm] for r in range(reps)
            if (json.dumps(c, sort_keys=True), r) not in done]
    print(f"{arm}: {len(jobs)} replicates to run ({len(done)} done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex, out.open("a") as f:
        futs = [ex.submit(replicate, *j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result()) + "\n")
            f.flush()
            if i % max(1, len(jobs) // 10) == 0:
                print(f"  {i}/{len(jobs)} [{time.time() - t0:.0f} s]", flush=True)


def cmd_summary(outdir):
    import pandas as pd
    rows = []
    for arm in ARMS:
        p = outdir / f"{arm}.jsonl"
        if not p.exists():
            continue
        df = pd.DataFrame([json.loads(l) for l in p.read_text().splitlines()])
        cols = list(ARMS[arm][0])
        for keys, g in df.groupby(cols):
            row = {"arm": arm, **dict(zip(cols, keys)), "reps": len(g)}
            k = row["kappa"]
            for suf in ("", "_naive"):
                if f"est{suf}" in g and f"lo{suf}" in g:
                    e = g[f"est{suf}"]
                    row.update({f"mean{suf}": e.mean(), f"median{suf}": e.median(), f"bias{suf}": e.mean() - k,
                                f"rmse{suf}": float(np.sqrt(((e - k) ** 2).mean())),
                                f"coverage{suf}": float(((g[f"lo{suf}"] <= k) & (k <= g[f"hi{suf}"])).mean())})
            if arm == "speeds":
                E = np.array(g["est_i"].tolist())
                L, H = np.array(g["lo_i"].tolist()), np.array(g["hi_i"].tolist())
                row.update({"speeds_mean_min": E.mean(0).min(), "speeds_mean_max": E.mean(0).max(),
                            "speeds_sd_min": E.std(0).min(), "speeds_sd_max": E.std(0).max(),
                            "speeds_coverage": float(((L <= k) & (k <= H)).mean())})
            if arm == "stage1":
                for c in [c for c in g.columns if c.endswith(("_mean_abs_err", "_new_events_1y", "kappa_only",
                                                              "kappa_delta"))]:
                    row[c] = g[c].mean()
                for c in ("reject_omhn_gauge", "reject_cmhn_gauge"):
                    row[c] = float(g[c].mean())
            if "reject_kappa0" in g:
                row["power_kappa_gt_0"] = float(g["reject_kappa0"].mean())
            if "sampled" in g:
                row["sampled_mean"] = g["sampled"].mean()
            if "new_events_seen" in g:
                row["new_events_seen_mean"] = g["new_events_seen"].mean()
            row["seconds_mean"] = g["seconds"].mean()
            rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(outdir / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 60, "display.precision", 4):
        print(s.to_string(index=False))


def _f(x, d=3):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def cmd_tables(outdir):
    """Markdown tables of every arm (written to <out>/tables.md), from the per-replicate JSONL files."""
    import pandas as pd
    L = []
    load = lambda arm: (pd.DataFrame([json.loads(l) for l in (outdir / f"{arm}.jsonl").read_text().splitlines()])
                        if (outdir / f"{arm}.jsonl").exists() else None)

    def est_cols(g, k, suf=""):
        e = g[f"est{suf}"]
        cov = ((g[f"lo{suf}"] <= k) & (k <= g[f"hi{suf}"])).mean()
        return [_f(e.mean()), _f(e.median()), _f(e.mean() - k, 4), _f(np.sqrt(((e - k) ** 2).mean()), 4),
                _f(100 * np.sqrt(((e - k) ** 2).mean()) / k, 0), _f(100 * cov, 1)]

    df = load("core")
    if df is not None:
        L += ["### A. Exact genotypes, network known", "",
              "| kappa | pairs | reps | mean | median | bias | RMSE | RMSE % | coverage % | new events seen | "
              "P(reject kappa = 0) % |", "|" + "---|" * 11]
        for (k, N), g in df.groupby(["kappa", "pairs"]):
            L.append("| " + " | ".join([f"{k:g}", str(N), str(len(g)), *est_cols(g, k),
                                         _f(g["new_events_seen"].mean(), 1),
                                         _f(100 * g["reject_kappa0"].mean(), 1)]) + " |")
        L.append("")
    for arm, title, keys in (("misclass", "B. Misclassified second genotype (15 % FN, 0.5 % FP)", ["pairs"]),
                             ("death", "C. Death before the second sample", ["death_scale", "beta_scale"]),
                             ("triggered", "D. Biopsy timing triggered by the genotype", ["rho"])):
        df = load(arm)
        if df is None:
            continue
        L += [f"### {title}", "", "| " + " | ".join(keys) + " | reps | sampled | estimator | mean | median | bias | "
              "RMSE | RMSE % | coverage % |", "|" + "---|" * (len(keys) + 9)]
        notes = []
        for kv, g in df.groupby(keys):
            kv = kv if isinstance(kv, tuple) else (kv,)
            k = g["kappa"].iloc[0]
            for suf, lab in (("", "modelled"), ("_naive", "naive")):
                L.append("| " + " | ".join([*(f"{v:g}" for v in kv), str(len(g)), _f(g["sampled"].mean(), 1), lab,
                                             *est_cols(g, k, suf)]) + " |")
            if arm == "misclass":
                notes.append(f"- {kv[0]} pairs: the likelihood-ratio test of kappa = 0 (modelled errors) rejects "
                             f"in {_f(100 * g['reject_kappa0'].mean(), 1)} % of replicates.")
            if arm == "triggered":
                notes.append(f"- rho = {kv[0]:g}: estimated rho has mean {_f(g['rho_hat'].mean())} "
                             f"(SD {_f(g['rho_hat'].std())}); sampled within 3 years: "
                             f"{_f(g['sampled'].mean(), 1)} of {g['pairs'].iloc[0]}.")
        L += ["", *notes, ""] if notes else [""]
    df = load("speeds")
    if df is not None:
        T = load_truth()
        E, Lo, Hi = (np.array(df[c].tolist()) for c in ("est_i", "lo_i", "hi_i"))
        k = df["kappa"].iloc[0]
        L += [f"### E. Ten event-specific speeds from {df['pairs'].iloc[0]} pairs (truth: all {k:g})", "",
              "| event | mean | median | SD | coverage % |", "|---|---|---|---|---|"]
        for i, nm in enumerate(T["names"]):
            L.append(f"| {nm} | {_f(E[:, i].mean())} | {_f(np.median(E[:, i]))} | {_f(E[:, i].std())} | "
                     f"{_f(100 * ((Lo[:, i] <= k) & (k <= Hi[:, i])).mean(), 1)} |")
        L.append("")
    df = load("stage1")
    if df is not None:
        L += ["### F. Network estimated from 2,000 tumours; which gauge moves at speed kappa?", "",
              "| truth | reps | estimator | mean kappa | new events in 1 y (truth) | mean abs. error | "
              "LR test rejects this gauge % |", "|---|---|---|---|---|---|---|"]
        for tg, g in df.groupby("truth_gauge"):
            tr = _f(g["true_new_events_1y"].iloc[0])
            for tag in ("omhn", "cmhn"):
                L.append(f"| {tg} | {len(g)} | kappa only, {tag} gauge | {_f(g[f'{tag}_kappa_only'].mean())} | "
                         f"{_f(g[f'{tag}_kappa_only_new_events_1y'].mean())} ({tr}) | "
                         f"{_f(g[f'{tag}_kappa_only_mean_abs_err'].mean())} | "
                         f"{_f(100 * g[f'reject_{tag}_gauge'].mean(), 1)} |")
            best = np.where(g["omhn_ll_kappa_delta"] >= g["cmhn_ll_kappa_delta"], "omhn", "cmhn")
            kd = np.array([g[f"{b}_kappa_delta"].iloc[i] for i, b in enumerate(best)])
            ne = np.array([g[f"{b}_kappa_delta_new_events_1y"].iloc[i] for i, b in enumerate(best)])
            ae = np.array([g[f"{b}_kappa_delta_mean_abs_err"].iloc[i] for i, b in enumerate(best)])
            L.append(f"| {tg} | {len(g)} | kappa and delta | {_f(kd.mean())} | {_f(ne.mean())} ({tr}) | "
                     f"{_f(ae.mean())} | |")
        L.append("")
    (outdir / "tables.md").write_text("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("arm", choices=list(ARMS))
    r.add_argument("--reps", type=int, default=100)
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--out", type=Path, default=OUT)
    sm = sub.add_parser("summary")
    sm.add_argument("--out", type=Path, default=OUT)
    tb = sub.add_parser("tables")
    tb.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a.arm, a.reps, a.workers, a.out)
    elif a.cmd == "summary":
        cmd_summary(a.out)
    else:
        cmd_tables(a.out)


if __name__ == "__main__":
    main()
