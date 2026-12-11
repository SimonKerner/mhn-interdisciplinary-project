"""How much information about the clock kappa does each kind of data carry? (11 Dec 2026)

    python scripts/clock_information.py                    # everything (about 5-10 min on a laptop)
    python scripts/clock_information.py --skip-survival    # pairs, timed cross-sections, checks only (< 1 min)

Reproduces the numbers of docs/clock_evidence_2026-12-11.md from the calibrated TCGA-LUAD truth
(results/wp3/truth_tcga_luad.json). Independent of the smhn engine: dense matrix exponentials for the
genotype-only designs and sparse uniformization for the survival design. Needs numpy, scipy, pandas.

Outputs (in --out, default results/clock/):
  checks.json                       Proposition A/B and clock-event checks
  info_pairs_timedcs.csv            Fisher information per patient: repeat genotype / timed cross-section
  info_eventspecific_pairs.json     SEs of event-specific speeds and of (kappa, delta) with 150 pairs
  info_survival.json                raw and efficient Fisher information for kappa from survival data
  kappa_information_by_design.csv   the summary table of the write-up

Definitions. Information is the expected Fisher information about kappa (per year^-2) per patient.
* survival: genotype at diagnosis ~ p_D (oMHN cross-section), covariates from the real pool (stage stratum x
  two covariate groups), censoring from the reverse Kaplan-Meier of the 391 real patients. "Efficient" projects
  out the baseline (alpha, time shape psi_1..4, stratum levels eta_1..3) and optionally beta (10 events).
* pair: second genotype of the same lineage s years after diagnosis, no death selection
  (checked: selection changes 41.7 -> 41.5), optionally with per-event misclassification.
* timed cross-section: one genotype taken s years after diagnosis, none at diagnosis.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve_triangular
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------------------------- model
def bits_of(n):
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(float)


def mhn_rates(theta):
    n = theta.shape[0]
    b = bits_of(n)
    d = np.diag(theta)
    off = theta - np.diag(d)
    return np.where(b == 0, np.exp(d[None, :] + b @ off.T), 0.0)   # R[x, i] = lambda_i(x)


def q_parts(theta):
    """sparse Q (column convention Q[y, x] = rate x -> y), exit rates, per-event generators Q_i."""
    n = theta.shape[0]
    N = 2**n
    b = bits_of(n)
    R = mhn_rates(theta)
    Qi = []
    for i in range(n):
        xs = np.where(b[:, i] == 0)[0]
        Qi.append((sp.csr_matrix((R[xs, i], (xs + (1 << i), xs)), shape=(N, N)) - sp.diags(R[:, i])).tocsr())
    return sum(Qi).tocsr(), R.sum(1), Qi


def cross_section(theta, omega):
    """oMHN distribution at observation, p = U (U - Q)^-1 e_0 (omega=None: cMHN)."""
    n = theta.shape[0]
    N = 2**n
    Q, _, _ = q_parts(theta)
    u = np.exp(bits_of(n) @ omega) if omega is not None else np.ones(N)
    e0 = np.zeros(N)
    e0[0] = 1
    return u * spsolve_triangular((sp.diags(u) - Q).tocsr(), e0, lower=True)


def misclassify(P, n, fn, fp):
    """per-event misclassification of probability columns (fn: present->absent, fp: absent->present)."""
    if fn == 0 and fp == 0:
        return P
    M1 = np.array([[1 - fp, fn], [fp, 1 - fn]])
    k = P.shape[1]
    T = P.reshape((2,) * n + (k,))
    for ax in range(n):
        T = np.moveaxis(np.tensordot(M1, T, axes=([1], [ax])), 0, ax)
    return T.reshape(2**n, k)


# ----------------------------------------------------------------------------------------------- checks
def run_checks(seed=20261211):
    rng = np.random.default_rng(seed)
    n4 = 4
    th = rng.normal(0, 0.8, (n4, n4))
    np.fill_diagonal(th, rng.normal(-0.5, 0.5, n4))
    om = rng.normal(0, 0.7, n4)
    b4 = bits_of(n4)
    Q4, _, _ = q_parts(th)
    u4 = np.exp(b4 @ om)
    p = cross_section(th, om)
    s = np.exp(rng.normal(0, 1.0, 2**n4))                  # arbitrary state-dependent speed
    e0 = np.zeros(2**n4)
    e0[0] = 1
    ps = (u4 * s) * spsolve_triangular((sp.diags(u4 * s) - Q4 @ sp.diags(s)).tocsr(), e0, lower=True)
    Pa = sla.expm(Q4.toarray())[:, 1]
    Pb = sla.expm((Q4 @ sp.diags(s)).toarray())[:, 1]
    delta = rng.normal(0, 0.7, n4)
    th_d = th + np.tile(delta, (n4, 1)) * (1 - np.eye(n4))
    om_d = om + delta

    def with_clock(t, o, lam=0.6):
        k = t.shape[0]
        A = np.zeros((k + 1, k + 1))
        A[:k, :k] = t
        A[k, k] = np.log(lam)                            # independent clock event
        return cross_section(A, np.append(o, 0.0))

    return {
        "propA_max_abs_change_cross_section_under_arbitrary_speed": float(np.abs(ps - p).max()),
        "propB_max_abs_change_known_time_observation": float(np.abs(Pb - Pa).max()),
        "T8_gauge_max_abs_change_network_alone": float(np.abs(cross_section(th_d, om_d) - p).max()),
        "clock_event_max_abs_change_gauge_pair": float(np.abs(with_clock(th_d, om_d) - with_clock(th, om)).max()),
    }


# ----------------------------------------------------------------------------------------------- pairs
def info_pairs(Qd, pD, n, kappa, s, fn=0.0, fp=0.0):
    E = sla.expm(s * kappa * Qd)
    D = s * Qd @ E                                       # d/dkappa exp(s kappa Q)
    E, D = misclassify(E, n, fn, fp), misclassify(D, n, fn, fp)
    with np.errstate(divide="ignore", invalid="ignore"):
        per = np.where(E > 1e-300, D**2 / E, 0.0).sum(0)
    return float(pD @ per)


def info_timed_cs(Qd, pD, n, kappa, s, fn=0.0, fp=0.0):
    p = sla.expm(s * kappa * Qd) @ pD
    d = s * Qd @ p
    p, d = misclassify(p[:, None], n, fn, fp)[:, 0], misclassify(d[:, None], n, fn, fp)[:, 0]
    m = p > 1e-300
    return float((d[m] ** 2 / p[m]).sum())


def fisher_from_derivs(E, Ls, pD):
    m = E > 1e-300
    W = np.where(m, 1 / np.where(m, E, 1), 0.0) * pD[None, :]
    return np.array([[float((La * Lb * W).sum()) for Lb in Ls] for La in Ls])


def pairs_eventspecific(Qd, Qi, B, pD, n, names, kappa=0.1, s=1.0, n_pairs=150):
    G = s * kappa * Qd
    E = sla.expm(G)
    out = {}
    Ls = [sla.expm_frechet(G, s * q.toarray(), compute_expm=False) for q in Qi]          # d/dkappa_i
    for label, (fn, fp) in {"exact": (0, 0), "noisy": (0.15, 0.005)}.items():
        I = fisher_from_derivs(misclassify(E, n, fn, fp), [misclassify(L, n, fn, fp) for L in Ls], pD)
        se = np.sqrt(np.diag(np.linalg.inv(n_pairs * I)))
        out[f"event_specific_SE_{label}"] = dict(zip(names, map(float, se)))
        out[f"common_kappa_info_{label}"] = float(I.sum())
    dirs = [s * Qd] + [s * kappa * Qd @ np.diag(B[:, j]) for j in range(n)]               # kappa, delta_j
    I = fisher_from_derivs(E, [sla.expm_frechet(G, D, compute_expm=False) for D in dirs], pD)
    se = np.sqrt(np.diag(np.linalg.inv(n_pairs * I)))
    ev = np.linalg.eigvalsh(I)
    out.update({"kappa_delta_SE_kappa": float(se[0]), "kappa_delta_SE_delta": dict(zip(names, map(float, se[1:]))),
                "kappa_delta_min_eigenvalue": float(ev.min()), "n_pairs": n_pairs, "kappa": kappa, "s_years": s})
    return out


# ----------------------------------------------------------------------------------------------- survival
class SurvivalDesign:
    def __init__(self, truth, Q, exitr, B, dt=1 / 12):
        P = truth["params"]
        self.Q, self.exitr, self.B = Q, exitr, B
        self.N = Q.shape[0]
        self.alpha, self.beta, self.gamma = P["alpha"], np.array(P["beta"]), np.array(P["gamma"])
        self.LB = np.array(P["log_baseline"])
        self.cuts = np.array(truth["baseline"]["cuts"])
        Zp, stp = np.array(truth["Z_pool"]), np.array(truth["stratum_pool"])
        ct, ce = np.array(truth["censor_time"]), np.array(truth["censor_event"])
        cv = np.exp(Zp @ self.gamma)
        self.groups = []                                    # stratum x (below / above stratum median)
        for s in range(self.LB.shape[0]):
            cs = cv[stp == s]
            med = np.median(cs)
            for m in (cs <= med, cs > med):
                if m.sum():
                    self.groups.append((s, float(np.exp(np.log(cs[m]).mean())), m.sum() / len(cv)))
        order = np.argsort(ct)                              # reverse KM of censoring
        tt, cc = ct[order], 1 - ce[order]
        ut = np.unique(tt)
        G, g = [], 1.0
        for u in ut:
            g *= 1 - ((tt == u) & (cc == 1)).sum() / (tt >= u).sum()
            G.append(g)
        G = np.array(G)
        tmax = float(tt.max())
        self.dt = dt
        self.K = int(np.ceil(tmax / dt))
        grid = np.arange(self.K + 1) * dt
        idx = np.searchsorted(ut, grid, side="right") - 1
        Gk = np.where(idx >= 0, G[np.clip(idx, 0, None)], 1.0) * (grid < tmax)
        self.Gl, self.Gr = Gk[:-1], Gk[1:]
        self.cm = np.maximum(-np.diff(np.append(Gk, 0.0)), 0)[:-1]
        self.piece = [int(np.clip(np.searchsorted(self.cuts, t + dt / 2, side="right") - 1, 0, len(self.cuts) - 1))
                      for t in grid[:-1]]

    def propagate(self, kappa, s, c, start, LB=None, al=None, be=None, tol=1e-13):
        LB = self.LB if LB is None else LB
        mu = np.exp((self.alpha if al is None else al) + self.B @ (self.beta if be is None else be))
        V = np.zeros((self.N, len(start)))
        V[start, np.arange(len(start))] = 1.0
        S = np.empty((self.K + 1, len(start)))
        F0 = np.empty((self.K, len(start)))
        F1 = np.empty((self.K, len(start)))
        cache = {}
        for k in range(self.K):
            m = self.piece[k]
            hz = c * np.exp(LB[s, m]) * mu
            S[k] = V.sum(0)
            F0[k] = hz @ V
            if m not in cache:
                lam = float((kappa * self.exitr + hz).max()) * 1.0001
                Pm = (sp.identity(self.N, format="csr") + (kappa * self.Q - sp.diags(hz)) / lam).tocsr()
                J = int(poisson.isf(tol, lam * self.dt)) + 2
                cache[m] = (Pm, poisson.pmf(np.arange(J + 1), lam * self.dt))
            Pm, w = cache[m]
            acc, T = w[0] * V, V
            for j in range(1, len(w)):
                T = Pm @ T
                acc = acc + w[j] * T
            V = acc
            F1[k] = hz @ V
        S[self.K] = V.sum(0)
        return S, F0, F1

    def info(self, k0, pD, thr, with_nuisance, h=1e-4, eps=1e-5):
        start = np.where(pD > thr)[0]
        wx = pD[start] / pD[start].sum()
        n = len(self.beta)
        S_, M_ = self.LB.shape                               # strata, baseline pieces
        p = 1 + ((1 + (M_ - 1) + (S_ - 1) + n) if with_nuisance else 0)   # kappa, alpha, psi, eta, beta
        Itot = np.zeros((p, p))
        logs = lambda t: [np.log(a) for a in t]
        for s, c, w in self.groups:
            run = lambda kappa=k0, **kw: self.propagate(kappa, s, c, start, **kw)
            if k0 == 0.0:
                L0, L1, L2 = logs(run(0.0)), logs(run(h)), logs(run(2 * h))
                base = [np.exp(a) for a in L0]
                dk = [(-3 * a + 4 * b - d) / (2 * h) for a, b, d in zip(L0, L1, L2)]
            else:
                Lp, Lm = logs(run(k0 + h)), logs(run(k0 - h))
                base = run(k0)
                dk = [(a - b) / (2 * h) for a, b in zip(Lp, Lm)]
            derivs = [dk]
            if with_nuisance:
                Lb = logs(base)
                fd = lambda out: [(a - b) / eps for a, b in zip(logs(out), Lb)]
                derivs.append(fd(run(al=self.alpha + eps)))
                for m in range(1, self.LB.shape[1]):
                    LBp = self.LB.copy()
                    LBp[:, m] += eps
                    derivs.append(fd(run(LB=LBp)))
                for st in range(1, self.LB.shape[0]):
                    if st == s:
                        LBp = self.LB.copy()
                        LBp[st, :] += eps
                        derivs.append(fd(run(LB=LBp)))
                    else:
                        derivs.append([np.zeros_like(a) for a in Lb])
                for j in range(n):
                    bj = self.beta.copy()
                    bj[j] += eps
                    derivs.append(fd(run(be=bj)))
            dS, dF0, dF1 = (np.array([d[i] for d in derivs]) for i in range(3))
            S_, F0_, F1_ = base
            w0 = 0.5 * self.dt * F0_ * self.Gl[:, None]
            w1 = 0.5 * self.dt * F1_ * self.Gr[:, None]
            ws = S_[1:] * self.cm[:, None]
            Ix = (np.einsum("akx,bkx,kx->abx", dF0, dF0, w0) + np.einsum("akx,bkx,kx->abx", dF1, dF1, w1)
                  + np.einsum("akx,bkx,kx->abx", dS[:, 1:], dS[:, 1:], ws))
            Itot += w * np.einsum("abx,x->ab", Ix, wx)
        res = {"raw": float(Itot[0, 0]), "start_states": int(len(start)), "mass": float(pD[start].sum())}
        if with_nuisance:
            Ikn, Inn = Itot[0, 1:], Itot[1:, 1:]
            b = list(range(8))
            res["efficient_baseline"] = float(Itot[0, 0] - Ikn[b] @ np.linalg.solve(Inn[np.ix_(b, b)], Ikn[b]))
            res["efficient_baseline_beta"] = float(Itot[0, 0] - Ikn @ np.linalg.solve(Inn, Ikn))
        return res


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", default=str(ROOT / "results/wp3/truth_tcga_luad.json"))
    ap.add_argument("--out", default=str(ROOT / "results/clock"))
    ap.add_argument("--skip-survival", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    truth = json.loads(Path(a.truth).read_text())
    LT = np.array(truth["log_theta"])
    theta, omega = LT[:-1], LT[-1]
    n = theta.shape[0]
    names = truth["event_names"]
    B = bits_of(n)
    Q, exitr, Qi = q_parts(theta)
    Qd = Q.toarray()
    pD = cross_section(theta, omega)
    print(f"E[Lambda(x0)] = {float(exitr @ pD):.3f} MHN units (new events per pair-year = kappa x this)")

    checks = run_checks()
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    print("checks:", json.dumps(checks))

    rows = []
    for kap in (0.05, 0.1, 0.25):
        for s in (0.5, 1.0, 2.0, 3.0):
            rows.append(dict(kappa=kap, s_years=s,
                             I_pair=info_pairs(Qd, pD, n, kap, s),
                             I_pair_noisy=info_pairs(Qd, pD, n, kap, s, 0.15, 0.005),
                             I_timedCS=info_timed_cs(Qd, pD, n, kap, s),
                             I_timedCS_noisy=info_timed_cs(Qd, pD, n, kap, s, 0.15, 0.005)))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "info_pairs_timedcs.csv", index=False)
    print(tab.round(3).to_string(index=False))

    ev = pairs_eventspecific(Qd, Qi, B, pD, n, names)
    (out / "info_eventspecific_pairs.json").write_text(json.dumps(ev, indent=2))
    print(f"150 pairs: SE(kappa | delta fixed) = {1 / np.sqrt(150 * ev['common_kappa_info_exact']):.4f}, "
          f"SE(kappa | delta estimated) = {ev['kappa_delta_SE_kappa']:.4f}")

    surv = {}
    if not a.skip_survival:
        des = SurvivalDesign(truth, Q, exitr, B)
        surv["raw_361_states"] = {str(k): des.info(k, pD, 1e-4, False)["raw"] for k in (0.0, 0.1, 0.25)}
        print("survival raw I_kk (361 start states):", surv["raw_361_states"], f"[{time.time() - t0:.0f} s]")
        for k in (0.1, 0.0):
            surv[f"kappa={k}"] = des.info(k, pD, 1e-3, True)
            print(f"survival kappa0={k}:", surv[f"kappa={k}"], f"[{time.time() - t0:.0f} s]")
        (out / "info_survival.json").write_text(json.dumps(surv, indent=2))

    t = tab.set_index(["kappa", "s_years"])
    summ = [("pair, 0.5 y, exact", None, t.loc[(0.1, 0.5), "I_pair"], t.loc[(0.25, 0.5), "I_pair"]),
            ("pair, 1 y, exact", None, t.loc[(0.1, 1.0), "I_pair"], t.loc[(0.25, 1.0), "I_pair"]),
            ("pair, 1 y, 15% FN / 0.5% FP", None, t.loc[(0.1, 1.0), "I_pair_noisy"], t.loc[(0.25, 1.0), "I_pair_noisy"]),
            ("pair, 2 y, exact", None, t.loc[(0.1, 2.0), "I_pair"], t.loc[(0.25, 2.0), "I_pair"]),
            ("one genotype at known time 1 y, none at diagnosis", None, t.loc[(0.1, 1.0), "I_timedCS"],
             t.loc[(0.25, 1.0), "I_timedCS"])]
    if surv:
        summ = [("survival, raw I_kk", surv["kappa=0.0"]["raw"], surv["kappa=0.1"]["raw"], surv["raw_361_states"]["0.25"]),
                ("survival, efficient (baseline)", surv["kappa=0.0"]["efficient_baseline"],
                 surv["kappa=0.1"]["efficient_baseline"], None),
                ("survival, efficient (baseline + beta)", surv["kappa=0.0"]["efficient_baseline_beta"],
                 surv["kappa=0.1"]["efficient_baseline_beta"], None)] + summ
    pd.DataFrame(summ, columns=["data per patient", "kappa=0", "kappa=0.1", "kappa=0.25"]).to_csv(
        out / "kappa_information_by_design.csv", index=False)
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
