"""Independent Monte-Carlo check of the survival information about kappa (TCGA-LUAD truth), with the smhn engine.

    python scripts/check_survival_information_mc.py [--N 4000] [--seed 20261211] [--out results/clock]

scripts/clock_information.py computes the expected Fisher information about kappa from survival data
analytically (own uniformization code, covariates in groups, most likely genotypes only). Here the same
quantity is estimated a different way: simulate a large cohort from the truth with the repository's simulator,
compute every patient's score vector with the repository's engine (central finite differences of
``loglik_terms`` along kappa, alpha, the time shape, the stratum levels, beta and gamma), and average the outer products (the Fisher information equals the
variance of the score at the true parameters). Efficient information = Schur complement after projecting out
the nuisance parameters. Bootstrap over patients gives Monte-Carlo standard errors.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from smhn.study import Truth, simulate_cohort
from smhn.survival import Baseline, SurvivalEngine, SurvivalParams

ROOT = Path(__file__).resolve().parents[1]


def perturbations(p, h):
    """(name, params+h, params-h) along the nuisance directions of scripts/clock_information.py:
    kappa, alpha, time shape psi_m (log baseline of piece m in every stratum), stratum levels eta_s, beta, gamma."""
    out = []
    def mk(**kw):
        d = dict(alpha=p.alpha, beta=p.beta.copy(), gamma=p.gamma.copy(), log_baseline=p.log_baseline.copy(),
                 kappa=p.kappa)
        d.update(kw)
        return SurvivalParams(**d)
    out.append(("kappa", mk(kappa=p.kappa + h), mk(kappa=p.kappa - h) if p.kappa > 0 else None))
    out.append(("alpha", mk(alpha=p.alpha + h), mk(alpha=p.alpha - h)))
    S_, M_ = p.log_baseline.shape
    for m in range(1, M_):
        up, dn = p.log_baseline.copy(), p.log_baseline.copy()
        up[:, m] += h
        dn[:, m] -= h
        out.append((f"psi{m}", mk(log_baseline=up), mk(log_baseline=dn)))
    for s in range(1, S_):
        up, dn = p.log_baseline.copy(), p.log_baseline.copy()
        up[s, :] += h
        dn[s, :] -= h
        out.append((f"eta{s}", mk(log_baseline=up), mk(log_baseline=dn)))
    for j in range(len(p.beta)):
        up, dn = p.beta.copy(), p.beta.copy()
        up[j] += h
        dn[j] -= h
        out.append((f"beta{j}", mk(beta=up), mk(beta=dn)))
    for j in range(len(p.gamma)):
        up, dn = p.gamma.copy(), p.gamma.copy()
        up[j] += h
        dn[j] -= h
        out.append((f"gamma{j}", mk(gamma=up), mk(gamma=dn)))
    return out


def scores(eng, theta, p, h=1e-5):
    """per-patient score vectors (N, number of directions); kappa = 0 uses a second-order forward difference."""
    dirs = perturbations(p, h)
    S = np.empty((eng.data.N, len(dirs)))
    for k, (name, pp, pm) in enumerate(dirs):
        if pm is None:
            p2 = SurvivalParams(p.alpha, p.beta, p.gamma, p.log_baseline, kappa=p.kappa + 2 * h)
            S[:, k] = (-3 * eng.loglik_terms(theta, p) + 4 * eng.loglik_terms(theta, pp)
                       - eng.loglik_terms(theta, p2)) / (2 * h)
        else:
            S[:, k] = (eng.loglik_terms(theta, pp) - eng.loglik_terms(theta, pm)) / (2 * h)
    return S, [d[0] for d in dirs]


def efficient(I, k, nuis):
    Ikn = I[k, nuis]
    return float(I[k, k] - Ikn @ np.linalg.solve(I[np.ix_(nuis, nuis)], Ikn))


def summarize(S, names):
    I = S.T @ S / len(S)
    idx = {nm: i for i, nm in enumerate(names)}
    base = [idx["alpha"]] + [i for nm, i in idx.items() if nm.startswith(("psi", "eta"))]
    beta = [i for nm, i in idx.items() if nm.startswith("beta")]
    k = idx["kappa"]
    return {"raw": float(I[k, k]), "efficient_baseline": efficient(I, k, base),
            "efficient_baseline_beta": efficient(I, k, base + beta),
            "efficient_all": efficient(I, k, [i for i in range(len(names)) if i != k]),
            "mean_score_kappa": float(S[:, k].mean()), "se_mean_score_kappa": float(S[:, k].std() / np.sqrt(len(S)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "results/clock"))
    a = ap.parse_args()
    truth = Truth.load(ROOT / "results/wp3/truth_tcga_luad.json")
    out = {"N": a.N, "seed": a.seed}
    t0 = time.time()
    for kappa in (0.1, 0.0):
        rng = np.random.default_rng([a.seed, int(kappa * 1000)])
        data = simulate_cohort(truth, a.N, kappa, rng)
        bl = Baseline(truth.baseline.cuts, truth.baseline.n_strata)      # stratified: takes the truth as it is
        eng = SurvivalEngine(data, bl, chunk_size=64)
        S, names = scores(eng, truth.theta, truth.at_kappa(kappa))
        res = summarize(S, names)
        brng = np.random.default_rng(a.seed + 1)
        boots = [summarize(S[brng.integers(0, len(S), len(S))], names) for _ in range(a.boot)]
        res["bootstrap_se"] = {key: float(np.std([b[key] for b in boots])) for key in
                               ("raw", "efficient_baseline", "efficient_baseline_beta", "efficient_all")}
        res["deaths"] = int(data.event.sum())
        out[f"kappa={kappa}"] = res
        print(f"kappa = {kappa}: deaths {res['deaths']}/{a.N}; " + ", ".join(
            f"{key} {res[key]:.4f} (SE {res['bootstrap_se'][key]:.4f})"
            for key in ("raw", "efficient_baseline", "efficient_baseline_beta", "efficient_all"))
            + f"; mean kappa-score {res['mean_score_kappa']:.4f} (SE {res['se_mean_score_kappa']:.4f})"
            + f"  [{time.time() - t0:.0f} s]", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "info_survival_montecarlo.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
