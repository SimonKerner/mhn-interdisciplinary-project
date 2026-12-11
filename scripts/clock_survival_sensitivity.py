"""How much does the clock move survival, and how much the genotype? (TCGA-LUAD truth, 11 Dec 2026)

    python scripts/clock_survival_sensitivity.py [--kappa 0.1] [--out results/clock]

For the 120 most likely genotypes at diagnosis (about 90 % of the oMHN cross-section), reference covariates
(Z = 0) and each stage stratum, this compares S(t | x) at the given kappa with S(t | x) at kappa = 0, and the
expected number of new events within t years, which is zero at kappa = 0. The weights are the cross-section's.
The point: survival hardly depends on kappa (which is why survival data cannot estimate it), the genotype's
future depends on nothing else.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.linalg as sla

from smhn.crosssection import state_distribution
from smhn.generator import dense_generator, state_bits
from smhn.study import Truth
from smhn.survival import Baseline, predict_survival

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kappa", type=float, default=0.1)
    ap.add_argument("--top", type=int, default=120)
    ap.add_argument("--out", default=str(ROOT / "results/clock"))
    a = ap.parse_args()
    truth = Truth.load(ROOT / "results/wp3/truth_tcga_luad.json")
    n = truth.n
    pD = np.clip(np.asarray(state_distribution(truth.log_theta)), 0, None)
    pD /= pD.sum()
    top = np.argsort(pD)[::-1][: a.top]
    w = pD[top] / pD[top].sum()
    X = state_bits(n)[top].astype(int)
    times = np.array([1.0, 2.0, 5.0])
    # stratified layout, so that the truth's log_baseline (not of the shared form) is used exactly as it is
    bl = Baseline(truth.baseline.cuts, truth.baseline.n_strata)
    res = {"kappa": a.kappa, "genotypes": int(a.top), "mass": float(pD[top].sum()), "times": times.tolist(),
           "survival": {}}
    for st in range(truth.baseline.n_strata):
        Z = np.zeros((len(top), 2))
        strat = np.full(len(top), st)
        S0 = predict_survival(truth.theta, truth.at_kappa(0.0), X, times, bl, Z=Z, stratum=strat)
        S1 = predict_survival(truth.theta, truth.at_kappa(a.kappa), X, times, bl, Z=Z, stratum=strat)
        d = S1 - S0
        res["survival"][f"stratum_{st}"] = {
            "S_kappa0_population": (w @ S0).tolist(), "S_kappa_population": (w @ S1).tolist(),
            "mean_abs_diff": (w @ np.abs(d)).tolist(), "max_abs_diff": np.abs(d).max(0).tolist()}
    Q = np.asarray(dense_generator(truth.theta))
    assert np.abs(Q.sum(0)).max() < 1e-9 and abs(Q[1, 0] - np.exp(truth.theta[0, 0])) < 1e-12   # Q[y, x]: x -> y
    cnt = state_bits(n).sum(1)
    new = []
    for t in times:
        E = sla.expm(t * a.kappa * Q)
        new.append(float(w @ ((cnt @ E)[top] - cnt[top])))
    res["expected_new_events"] = new
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "survival_sensitivity_to_kappa.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
