"""WP3 simulation study driver (gate G3): calibrate a truth, run replicates in parallel, summarize.

    python scripts/wp3_simulation.py calibrate [--truth tcga_luad]        # -> results/wp3/truth_<name>.json
    python scripts/wp3_simulation.py run <study> [--workers 8] [--reps R]  # -> results/wp3/<study>.jsonl
    python scripts/wp3_simulation.py summary                               # -> results/wp3/summary.{csv,md}

Studies and truths are defined in configs/simulation.toml. ``run`` is resumable: replicates already in the
.jsonl file are skipped, so an interrupted run continues where it stopped. The workers ask XLA for one
thread, but in jax 0.7.1 XLA still splits large loops over a pool of all cores, so a worker uses about 3
cores; on a 10-core Mac the throughput is flat from 6 to 8 workers (implementation notes, finding 8). Run
one study at a time. Seeds are derived from the data-generating settings (truth, N, kappa, frailty) and the
replicate number only, so results do not depend on the number of workers or the order of completion, and
studies that differ only in the fitted method (oracle network, constant baseline, joint fit) fit the same
cohorts: common random numbers, so method comparisons are paired and need fewer replicates.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

OUT = Path("results/wp3")
_TRUTHS = {}


def scenario_list(name: str, st: dict) -> list[dict]:
    """All scenarios (N x kappa) of a study section, with stable keys and settings."""
    out = []
    for N in st["N"]:
        for kappa in st["kappa"]:
            sc = {"study": name, "truth": st["truth"], "N": int(N), "kappa": float(kappa),
                  "frailty_var": float(st.get("frailty_var", 0.0)), "oracle_theta": bool(st.get("oracle_theta", False)),
                  "profile_grid": st.get("profile_grid"), "joint": bool(st.get("joint", False)),
                  "joint_maxiter": int(st.get("joint_maxiter", 3000)),
                  "joint_reps": st.get("joint_reps"), "profile_reps": st.get("profile_reps"),
                  "fit_cuts": st.get("fit_cuts"), "kappa_starts": st.get("kappa_starts", [0.1, 0.5]),
                  "kappa_max": float(st.get("kappa_max", 2.0)), "free_fit": bool(st.get("free_fit", True))}
            sc["key"] = (f"{name}|{sc['truth']}|N={N}|kappa={kappa:g}|frailty={sc['frailty_var']:g}"
                         f"|oracle={int(sc['oracle_theta'])}")
            # the seed depends on how the data are generated, not on how they are fitted
            sc["data_key"] = f"{sc['truth']}|N={N}|kappa={kappa:g}|frailty={sc['frailty_var']:g}"
            out.append(sc)
    return out


def replicate_seed(key: str, rep: int) -> int:
    return int(np.random.SeedSequence([zlib.crc32(key.encode()), rep]).generate_state(1)[0])


def _progress_logger(path: str, prefix: str):
    """Append one timestamped line per call (short single writes to an O_APPEND file do not interleave)."""
    def log(msg):
        with open(path, "a") as fh:
            fh.write(f"{time.strftime('%H:%M:%S')} pid {os.getpid()} {prefix} {msg}\n")
    return log


def _work(args):
    sc, rep, truth_path, stage1_penalty = args
    warnings.simplefilter("ignore")
    from smhn.study import Truth, run_replicate
    from smhn.survival import Baseline

    if truth_path not in _TRUTHS:
        _TRUTHS[truth_path] = Truth.load(truth_path)
    truth = _TRUTHS[truth_path]
    fit_bl = None
    if sc["fit_cuts"] is not None:
        fit_bl = Baseline(tuple(sc["fit_cuts"]), truth.baseline.n_strata)
    # joint fit and profile on the first joint_reps / profile_reps replicates only (a random subset: the
    # replicate number does not depend on the data)
    joint = sc["joint"] and (sc["joint_reps"] is None or rep < sc["joint_reps"])
    grid = sc["profile_grid"] if sc["profile_reps"] is None or rep < sc["profile_reps"] else None
    rec = run_replicate(truth, sc["N"], sc["kappa"], replicate_seed(sc["data_key"], rep), frailty_var=sc["frailty_var"],
                        oracle_theta=sc["oracle_theta"], stage1_penalty=stage1_penalty, fit_baseline=fit_bl,
                        kappa_max=sc["kappa_max"], kappa_starts=tuple(sc["kappa_starts"]),
                        profile_grid=grid, joint=joint, joint_maxiter=sc["joint_maxiter"], free_fit=sc["free_fit"],
                        log=_progress_logger(str(OUT / f"{sc['study']}.log"), f"rep {rep}"))
    rec.update({"study": sc["study"], "scenario": sc["key"], "data_key": sc["data_key"], "rep": rep})
    return rec


def cmd_calibrate(cfg, cohorts_cfg, names, data_root):
    from smhn.data import load_cohort
    from smhn.progression import fit_progression
    from smhn.study import calibrate_truth
    from smhn.survival import Baseline

    for name in names:
        tc = cfg["truth"][name]
        cc = cohorts_cfg[tc["cohort"]]
        c = load_cohort(cc, data_root)
        ev = c.select_events(cc["min_event_frequency"], cc["max_events"])
        data = c.to_survival_data(ev, cc["covariates"], cc["stratum"], cc["stratum_levels"])
        pg = cohorts_cfg["progression"]
        st1 = fit_progression(data.X, kind="oMHN", penalty=tc.get("stage1_penalty", pg["penalty"]),
                              lambda_vector=pg["lambda_grid"], nfolds=pg["inner_folds"], seed=tc.get("seed", 0),
                              event_names=ev)
        unknown = set(tc.get("beta", {})) - set(ev)
        if unknown:
            raise ValueError(f"beta given for events that are not selected: {sorted(unknown)}")
        beta = [float(tc.get("beta", {}).get(e, 0.0)) for e in ev]
        bl = Baseline(tuple(cc["baseline_cuts"]), len(cc["stratum_levels"]), cc.get("baseline_shape", "stratified"),
                      tuple((tuple(st), tuple(pc)) for st, pc in cc.get("baseline_interactions", [])))
        truth = calibrate_truth(name, data, st1.log_theta, bl, beta, tc["gamma"],
                                info={"cohort": tc["cohort"], "N_real": data.N, "deaths_real": int(data.event.sum()),
                                      "stage1_lam": st1.lam, "stage1_penalty": st1.penalty,
                                      "strata": cc["stratum_levels"]})
        path = OUT / f"truth_{name}.json"
        truth.save(path)
        print(f"{name}: {data.N} patients, {data.event.sum()} deaths, {data.n} events, stage-1 lambda {st1.lam:.4g}, "
              f"fitted baseline {bl.shape} ({bl.n_params} parameters) -> {path}")
        print("  beta  :", dict(zip(ev, beta)))
        print("  rates :", np.round(truth.info["smoothed_rates"], 3).tolist())


def cmd_run(cfg, study, reps, workers):
    st = cfg["study"][study]
    R = int(reps if reps is not None else st["reps"])
    truth_path = str(OUT / f"truth_{st['truth']}.json")
    if not Path(truth_path).exists():
        sys.exit(f"{truth_path} is missing: run 'calibrate' first")
    out = OUT / f"{study}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["scenario"], r["rep"]))
    penalty = cfg["truth"][st["truth"]].get("stage1_penalty", "SYM_SPARSE")
    jobs = [(sc, rep, truth_path, penalty) for sc in scenario_list(study, st) for rep in range(R)
            if (sc["key"], rep) not in done]
    print(f"{study}: {len(jobs)} replicates to run ({len(done)} already done), {workers} workers; "
          f"progress in {OUT / (study + '.log')}", flush=True)
    if not jobs:
        return
    # fewer JAX threads per worker (set before the workers import jax). This stops Eigen's threading of
    # dot products; XLA's own loop splitting still uses all cores (jax 0.7.1, no flag for it)
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()
    n_done = 0
    with open(out, "a") as fh, ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(_work, j) for j in jobs]
        for f in as_completed(futs):
            try:
                rec = f.result()
            except Exception as exc:                          # report and go on; the replicate is rerun next time
                print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
                continue
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n_done += 1
            el = time.time() - t0
            lr = f"kappa-hat {rec['ts_kappa']:.3f}, p {rec['p_kappa']:.3g}, " if "p_kappa" in rec else ""
            print(f"  [{n_done}/{len(jobs)}] {rec['scenario']} rep {rec['rep']}: {lr}score p {rec['p_score']:.3g}, "
                  f"{rec['timing']['total'] / 60:.1f} min "
                  f"(elapsed {el / 60:.0f} min, ETA {el / n_done * (len(jobs) - n_done) / 60:.0f} min)", flush=True)


def cmd_summary():
    import pandas as pd

    from smhn.study import summarize

    recs = []
    for p in sorted(OUT.glob("*.jsonl")):
        recs += [json.loads(line) for line in p.read_text().splitlines()]
    if not recs:
        sys.exit("no results yet")
    tabs = []
    for study in sorted({r["study"] for r in recs}):
        t = summarize([r for r in recs if r["study"] == study])
        t.insert(0, "study", study)
        tabs.append(t)
    tab = pd.concat(tabs, ignore_index=True)
    tab.to_csv(OUT / "summary.csv", index=False)
    try:
        md = tab.round(4).to_markdown(index=False)           # needs the optional package tabulate
    except ImportError:
        md = tab.round(4).to_string(index=False)
    (OUT / "summary.md").write_text(md + "\n")
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(tab.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["calibrate", "run", "summary"])
    ap.add_argument("study", nargs="?")
    ap.add_argument("--config", default="configs/simulation.toml")
    ap.add_argument("--cohorts", default="configs/cohorts.toml")
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--truth", action="append", help="truth(s) to calibrate (default: all)")
    ap.add_argument("--reps", type=int)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    cfg = tomllib.loads(Path(a.config).read_text())
    if a.command == "calibrate":
        cmd_calibrate(cfg, tomllib.loads(Path(a.cohorts).read_text()), a.truth or list(cfg["truth"]), a.data)
    elif a.command == "run":
        if not a.study:
            sys.exit(f"name a study: {list(cfg['study'])}")
        cmd_run(cfg, a.study, a.reps, a.workers)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
