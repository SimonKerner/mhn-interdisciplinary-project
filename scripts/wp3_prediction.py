"""WP3 prediction check on simulated cohorts: does the sMHN predict survival at least as well as a Cox model?

    python scripts/wp3_prediction.py run [--kappa 0 0.1 0.25] [--N 500 2000] [--reps 3] [--workers 2]
    python scripts/wp3_prediction.py summary                     # -> results/wp3/prediction_summary.csv

Simulated data only (gate G1/G3: no model comparison on the real cohorts before the plan is frozen). Each
replicate draws a training cohort of N patients and an independent test cohort (default 2,000) from the
calibrated LUAD truth at speed kappa, fits on the training cohort and predicts S(t | x, z, stage) for the test
patients:

    true        the data-generating model (true network and parameters): the best any model can do
    smhn_free   two-stage sMHN, kappa free in [0, 2] (stage-1 oMHN with lambda = 1/N, as in the replicates)
    smhn_k0     two-stage sMHN at kappa = 0: a piecewise-exponential PH model on the same predictors
    cox         Cox PH (lifelines), stratified by stage, genotype + age + sex
    km          Kaplan-Meier (no predictors)

Metrics on the test cohort: IBS over 0.5-3 years and Brier at 3 years (IPCW, censoring from the training
cohort), Uno's C at 3 years (risk = 1 - S(3)), and, because the truth is known, the RMSE of the predicted
against the true S(t | x, z, stage) at 1, 2 and 3 years (no censoring involved; the most sensitive measure).
Seeds are derived from (N, kappa, replicate) under their own key, so they do not overlap with the studies.
Resumable: replicates already in results/wp3/prediction.jsonl are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
import zlib
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

OUT = Path("results/wp3")
TRUTH = OUT / "truth_tcga_luad.json"
GRID = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
AT = [1.0, 2.0, 3.0]                       # times of the RMSE against the true survival
TAU = 3.0


def seed_for(N, kappa, rep):
    key = f"prediction|tcga_luad|N={N}|kappa={kappa:g}"
    return int(np.random.SeedSequence([zlib.crc32(key.encode()), rep]).generate_state(1)[0])


def _df(data, events, covs):
    import pandas as pd

    df = pd.DataFrame(np.asarray(data.X, float), columns=[e.replace("-", "_") for e in events])
    for j, c in enumerate(covs):
        df[c] = np.asarray(data.Z)[:, j]
    df["stage"] = np.asarray(data.stratum)
    df["time"], df["event"] = np.asarray(data.time), np.asarray(data.event).astype(int)
    return df


def _work(args):
    N, kappa, rep, n_test = args
    warnings.simplefilter("ignore")
    from smhn.baselines import CoxModel, KaplanMeier
    from smhn.crosssection import split_log_theta
    from smhn.fit import fit_survival
    from smhn.metrics import brier_score, integrated_brier_score, uno_c
    from smhn.progression import fit_progression
    from smhn.study import Truth, simulate_cohort
    from smhn.survival import Baseline, SurvivalEngine, predict_survival

    t0 = time.perf_counter()
    truth = Truth.load(TRUTH)
    rng = np.random.default_rng(seed_for(N, kappa, rep))
    train = simulate_cohort(truth, N, kappa, rng)
    test = simulate_cohort(truth, n_test, kappa, rng)
    ev, covs = list(truth.event_names), list(truth.covariate_names)
    times = np.concatenate([GRID, [t for t in AT if t not in GRID]])
    times.sort()

    def pred_smhn(theta, params, bl=truth.baseline):
        return predict_survival(theta, params, test.X, times, bl, Z=test.Z, stratum=test.stratum)

    # the true model: its calibrated baseline (a free rate per stage and piece) is written in the stratified
    # shape on the same cuts, with log b[0, 0] moved into alpha (the fitted models use the truth's shape)
    tp = truth.at_kappa(kappa)
    lb = np.asarray(tp.log_baseline, dtype=float)
    true_params = replace(tp, alpha=float(tp.alpha + lb[0, 0]), log_baseline=lb - lb[0, 0])
    true_bl = Baseline(truth.baseline.cuts, truth.baseline.n_strata)
    preds, info = {}, {}
    preds["true"] = pred_smhn(truth.theta, true_params, true_bl)

    st1 = fit_progression(train.X, kind="oMHN", penalty="SYM_SPARSE", lam=1.0 / N)
    theta = np.asarray(split_log_theta(st1.log_theta)[0])
    eng = SurvivalEngine(train, truth.baseline, chunk_size=64)
    tol = {"gtol": 1e-4, "ftol": 1e-8}
    null = fit_survival(eng, theta, kappa=0.0, **tol)
    starts = (0.1, 0.5) if N <= 500 else (0.1,)
    free = fit_survival(eng, theta, kappa_max=2.0, kappa_starts=starts, init=null.params, **tol)
    if free.loglik < null.loglik:
        free = null
    preds["smhn_k0"] = pred_smhn(theta, null.params)
    preds["smhn_free"] = pred_smhn(theta, free.params)
    info["kappa_hat"] = float(free.params.kappa)
    info["lr"] = float(2 * (free.loglik - null.loglik))
    # held-out log-likelihood per patient (full-likelihood models only)
    eng_test = SurvivalEngine(test, truth.baseline, chunk_size=64)
    info["test_ll"] = {"true": SurvivalEngine(test, true_bl, chunk_size=64).loglik(truth.theta, true_params) / n_test,
                       "smhn_k0": eng_test.loglik(theta, null.params) / n_test,
                       "smhn_free": eng_test.loglik(theta, free.params) / n_test}

    cox = CoxModel(strata="stage").fit(_df(train, ev, covs))
    preds["cox"] = cox.predict_survival(_df(test, ev, covs).drop(columns=["time", "event"]), times)
    preds["km"] = KaplanMeier().fit(train.time, train.event).predict_survival(n_test, times)

    gi = [int(np.where(times == t)[0][0]) for t in GRID]
    ai = [int(np.where(times == t)[0][0]) for t in AT]
    tau = int(np.where(times == TAU)[0][0])
    args = (train.time, train.event, test.time, test.event)
    metrics = {}
    for m, S in preds.items():
        metrics[m] = {"ibs": integrated_brier_score(*args, S[:, gi], GRID),
                      "brier3": brier_score(*args, S[:, tau], TAU),
                      "uno_c3": uno_c(*args, 1.0 - S[:, tau], TAU),
                      "rmse_true": {f"{t:g}": float(np.sqrt(np.mean((S[:, j] - preds["true"][:, j]) ** 2)))
                                    for t, j in zip(AT, ai)},
                      "mean_S3": float(S[:, tau].mean())}
    return {"N": N, "kappa_true": kappa, "rep": rep, "seed": seed_for(N, kappa, rep), "n_test": n_test,
            "deaths_train": int(train.event.sum()), "deaths_test": int(test.event.sum()),
            "metrics": metrics, **info, "minutes": (time.perf_counter() - t0) / 60}


def cmd_run(kappas, Ns, reps, workers, n_test):
    out = OUT / "prediction.jsonl"
    done = set()
    if out.exists():
        done = {(r["N"], r["kappa_true"], r["rep"]) for r in map(json.loads, out.read_text().splitlines())}
    jobs = [(N, k, rep, n_test) for N in Ns for k in kappas for rep in range(reps) if (N, k, rep) not in done]
    print(f"prediction: {len(jobs)} replicates to run ({len(done)} done), {workers} workers", flush=True)
    if not jobs:
        return
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["OMP_NUM_THREADS"] = "1"
    with open(out, "a") as fh, ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
        for f in as_completed([ex.submit(_work, j) for j in jobs]):
            try:
                rec = f.result()
            except Exception as exc:
                print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
                continue
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            m = rec["metrics"]
            print(f"  N={rec['N']} kappa={rec['kappa_true']:g} rep {rec['rep']}: kappa-hat {rec['kappa_hat']:.3f}; "
                  + ", ".join(f"{k} IBS {v['ibs']:.4f}" for k, v in m.items()) + f" ({rec['minutes']:.1f} min)",
                  flush=True)


def cmd_summary():
    import pandas as pd

    recs = [json.loads(line) for line in (OUT / "prediction.jsonl").read_text().splitlines()]
    rows = []
    for r in recs:
        for m, v in r["metrics"].items():
            rows.append({"N": r["N"], "kappa": r["kappa_true"], "rep": r["rep"], "model": m, "ibs": v["ibs"],
                         "brier3": v["brier3"], "uno_c3": v["uno_c3"],
                         "rmse_true": float(np.mean(list(v["rmse_true"].values()))),
                         "test_ll": r.get("test_ll", {}).get(m, np.nan), "kappa_hat": r["kappa_hat"]})
    df = pd.DataFrame(rows)
    # paired differences against Cox within each replicate (same training and test cohorts)
    cox = df[df.model == "cox"].set_index(["N", "kappa", "rep"])
    for c in ("ibs", "rmse_true", "uno_c3"):
        df[f"{c}_minus_cox"] = df[c].to_numpy() - cox.loc[list(zip(df.N, df.kappa, df.rep)), c].to_numpy()
    order = {"true": 0, "smhn_free": 1, "smhn_k0": 2, "cox": 3, "km": 4}
    tab = (df.groupby(["N", "kappa", "model"])
           .agg(reps=("rep", "size"), ibs=("ibs", "mean"), ibs_minus_cox=("ibs_minus_cox", "mean"),
                brier3=("brier3", "mean"), uno_c3=("uno_c3", "mean"), rmse_true=("rmse_true", "mean"),
                rmse_minus_cox=("rmse_true_minus_cox", "mean"), test_ll=("test_ll", "mean"),
                kappa_hat=("kappa_hat", "median"))
           .reset_index())
    tab["o"] = tab.model.map(order)
    tab = tab.sort_values(["N", "kappa", "o"]).drop(columns="o")
    tab.to_csv(OUT / "prediction_summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(tab.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "summary"])
    ap.add_argument("--kappa", type=float, nargs="+", default=[0.0, 0.1, 0.25])
    ap.add_argument("--N", type=int, nargs="+", default=[500, 2000])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-test", type=int, default=2000)
    a = ap.parse_args()
    if a.command == "run":
        cmd_run(a.kappa, a.N, a.reps, a.workers, a.n_test)
    else:
        cmd_summary()


if __name__ == "__main__":
    sys.exit(main())
