"""WP3: information about kappa per patient, and the cohort size a test of kappa = 0 needs.

    python scripts/wp3_information.py run [--truth tcga_luad] [--kappa 0.05 0.1 0.25 0.5] [--N 10000]
    python scripts/wp3_information.py summary

For one large cohort per kappa (a calibrated truth, true network), the LR statistic at the true kappa,
2 (l(kappa) - l(0)), estimates the noncentrality of the test; divided by N it is the information per patient.
Where the LR test is valid (power_large, power_2000: N >= 1,000), the cohort size for power 1 - b at level a is
about (z_a + z_b)^2 / (information per patient): 6.2 / info for 80 % power at the 5 % level of the boundary
test (critical value 2.71). The true network gives the information in the survival data alone; the oracle
study showed that the estimated network loses little of it. Checked against power_2000 (kappa = 0.25,
N = 2,000: median gain 5.7).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.stats import norm

OUT = Path("results/wp3")


def _work(args):
    truth_name, kappa, N, rep = args
    warnings.simplefilter("ignore")
    from smhn.fit import fit_survival
    from smhn.study import Truth, simulate_cohort
    from smhn.survival import SurvivalEngine

    t0 = time.perf_counter()
    key = f"information|{truth_name}|N={N}|kappa={kappa:g}"
    seed = int(np.random.SeedSequence([zlib.crc32(key.encode()), rep]).generate_state(1)[0])
    truth = Truth.load(OUT / f"truth_{truth_name}.json")
    data = simulate_cohort(truth, N, kappa, np.random.default_rng(seed))
    eng = SurvivalEngine(data, truth.baseline, chunk_size=64)
    tol = {"gtol": 1e-4, "ftol": 1e-9}
    null = fit_survival(eng, truth.theta, kappa=0.0, **tol)
    at = fit_survival(eng, truth.theta, kappa=kappa, init=null.params, **tol)
    gain = 2.0 * (at.loglik - null.loglik)
    return {"truth": truth_name, "kappa": kappa, "N": N, "rep": rep, "seed": seed, "deaths": int(data.event.sum()),
            "ll_kappa0": null.loglik, "ll_at_kappa": at.loglik, "gain": gain, "info_per_patient": gain / N,
            "minutes": (time.perf_counter() - t0) / 60}


def cmd_run(truth_name, kappas, N, reps, workers):
    out = OUT / "information.jsonl"
    done = set()
    if out.exists():
        done = {(r.get("truth", "tcga_luad"), r["kappa"], r["N"], r["rep"])
                for r in map(json.loads, out.read_text().splitlines())}
    jobs = [(truth_name, k, N, r) for k in kappas for r in range(reps) if (truth_name, k, N, r) not in done]
    print(f"information: {len(jobs)} cohorts to fit ({len(done)} done), {workers} workers", flush=True)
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
            print(f"  {truth_name} kappa {rec['kappa']:g}, N {rec['N']}: gain {rec['gain']:.2f}, per patient "
                  f"{rec['info_per_patient']:.2e} ({rec['minutes']:.1f} min)", flush=True)


def cmd_summary(alpha=0.05):
    recs = [json.loads(line) for line in (OUT / "information.jsonl").read_text().splitlines()]
    za = norm.ppf(1 - alpha)                    # boundary test: chi2 mixture, one-sided in the signed root
    print(f"cohort size for power at the {alpha:.0%} level (boundary LR test), from the information per patient")
    print("truth | kappa | N cohort | deaths | info/patient | N for 50 % | 80 % | 90 % power")
    for r in sorted(recs, key=lambda r: (r.get("truth", "tcga_luad"), r["kappa"], r["N"], r["rep"])):
        i = r["info_per_patient"]
        need = {p: (za + norm.ppf(p)) ** 2 / i if i > 0 else float("inf") for p in (0.5, 0.8, 0.9)}
        print(f"{r.get('truth', 'tcga_luad'):15s} | {r['kappa']:5.2f} | {r['N']:8d} | {r['deaths']:6d} | {i:12.2e} | "
              f"{need[0.5]:9.0f} | {need[0.8]:6.0f} | {need[0.9]:6.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "summary"])
    ap.add_argument("--truth", default="tcga_luad")
    ap.add_argument("--kappa", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5])
    ap.add_argument("--N", type=int, default=10000)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.command == "run":
        cmd_run(a.truth, a.kappa, a.N, a.reps, a.workers)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
