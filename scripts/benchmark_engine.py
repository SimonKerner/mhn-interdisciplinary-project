"""Timing of the sMHN engine and the estimators at the IDP's size (n = 10 events -> 1,024 states,
TCGA-LUAD-like N = 500, four stage strata with a piecewise baseline, two covariates).

Run: python -u scripts/benchmark_engine.py [N] [n_events] [--joint]

Measured on 2 vCPUs (8 Dec 2026, N = 500, n = 10): log-likelihood 0.2 s; value + gradient 1.5 s
(2.5 s including theta; up to ~3 s when kappa is large); fit at kappa = 0 about 1 minute; two-stage fit with
free kappa about 6 minutes (one start, ~110 evaluations).
"""
from __future__ import annotations

import sys
import time

import numpy as np

from smhn import Baseline, SurvivalData, SurvivalEngine, SurvivalParams
from smhn.crosssection import state_counts
from smhn.fit import fit_joint, fit_survival
from smhn.simulate import sample_genotypes, simulate_survival


def main(N: int = 500, n: int = 10, seed: int = 1, joint: bool = False):
    rng = np.random.default_rng(seed)
    p_ev = rng.uniform(0.05, 0.45, n)
    lt = np.diag(np.log(p_ev / (1 - p_ev)))
    off = rng.normal(0, 0.5, (n, n)) * (rng.random((n, n)) < 0.3)
    lt += off - np.diag(np.diag(off))
    lto = np.vstack([lt, rng.normal(0, 0.3, n)])
    bl = Baseline(cuts=(0.0, 0.5, 1.0, 2.0, 3.0), n_strata=4)
    truth = SurvivalParams(np.log(0.08), rng.normal(0.1, 0.25, n), [0.2, 0.1],
                           np.c_[np.zeros(4), rng.normal(0.2, 0.1, (4, 4))] + np.arange(4)[:, None] * 0.5, 0.25)
    X = sample_genotypes(lto, N, rng)
    Z = np.c_[rng.normal(0, 1, N), rng.integers(0, 2, N)]
    st = rng.choice(4, N, p=[0.5, 0.25, 0.18, 0.07])
    T, D, _ = simulate_survival(X, lt, truth, bl, rng, Z=Z, stratum=st, censor_times=rng.uniform(0.2, 8, N))
    d = SurvivalData(X, T, D, Z, st)
    eng = SurvivalEngine(d, bl, chunk_size=256)
    print(f"N = {N}, n = {n} ({2**n} states), deaths = {D.sum()}, grid steps = {len(eng.width)}")
    for label, kw in (("value", {}), ("value+grad (survival)", {"grad": True}),
                      ("value+grad (incl. theta)", {"grad": True, "theta": True})):
        for rep in range(2):                                    # first call includes compilation
            t0 = time.perf_counter()
            if kw.get("grad"):
                eng.value_and_grad(lt, truth, grad_theta=kw.get("theta", False))
            else:
                eng.loglik(lt, truth)
            dt = time.perf_counter() - t0
        print(f"  {label:28s} {dt:6.2f} s  (K = {eng.stats.K}, max Lam*dt = {eng.stats.max_lam_dt:.2f})")
    t0 = time.perf_counter()
    ph = fit_survival(eng, lt, kappa=0.0)
    print(f"fit at kappa = 0 (B3):          {time.perf_counter() - t0:6.1f} s, converged = {ph.converged}")
    t0 = time.perf_counter()
    ts = fit_survival(eng, lt, kappa_max=2.0, kappa_starts=(0.1,), init=ph.params)
    print(f"two-stage fit, kappa free:      {time.perf_counter() - t0:6.1f} s, kappa = {ts.params.kappa:.3f}, "
          f"converged = {ts.converged}, iterations = {ts.n_iter}")
    if joint:
        t0 = time.perf_counter()
        jt = fit_joint(eng, lto, state_counts(X), lam=1.0 / N, penalty="SYM_SPARSE", surv_init=ts.params,
                       kappa_starts=(ts.params.kappa,))
        print(f"joint fit (1 start):            {time.perf_counter() - t0:6.1f} s, kappa = {jt.params.kappa:.3f}, "
              f"converged = {jt.converged}, iterations = {jt.n_iter}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--joint"]
    main(*(int(a) for a in args[:2]), joint="--joint" in sys.argv)
