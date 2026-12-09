"""WP3: paired comparison of two studies that fit the same simulated cohorts (common random numbers).

    python scripts/wp3_paired.py results/wp3/power.jsonl results/wp3/oracle.jsonl      # A, B

Studies that differ only in the fitted method (oracle network, constant baseline, score test) share their
seeds, so their replicates are matched by (N, kappa_true, seed) and the cohorts are checked to agree (deaths).
Reports per study and kappa: nominal rejection of the LR and score tests, the AUC of LR and of the score
(kappa > 0 against the kappa = 0 arm of the same study), LR power at that arm's empirical 95th percentile, the
information at the true kappa, 2 (ll_at_truth - ll_kappa0), kappa-hat, beta RMSE and coverage; then the
paired differences B - A with sign counts.
"""
import json
import sys

import numpy as np
import pandas as pd


def load(p):
    return pd.DataFrame([json.loads(l) for l in open(p) if l.strip()])


def auc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def arm_stats(d):
    out = {}
    null = d[d.kappa_true == 0]
    crit = float(np.quantile(null.lr, 0.95)) if len(null) else np.nan
    for k, g in d.groupby("kappa_true"):
        bt = np.vstack(g.beta_true)
        r = {"reps": len(g), "deaths": g.deaths.mean(),
             "LR rej": (g.p_kappa < 0.05).mean(), "score rej": (g.p_score < 0.05).mean(),
             "kappa-hat med": g.ts_kappa.median(),
             "kappa-hat IQR": f"{g.ts_kappa.quantile(.25):.2f}-{g.ts_kappa.quantile(.75):.2f}",
             "at bound 0": g.kappa_at_bound.mean(), "at max": (g.ts_kappa >= 2 - 1e-6).mean(),
             "beta RMSE free": float(np.sqrt(((np.vstack(g.ts_beta) - bt) ** 2).mean(0)).mean()),
             "beta RMSE k0": float(np.sqrt(((np.vstack(g.ph_beta) - bt) ** 2).mean(0)).mean()),
             "theta err max med": g.theta_error_max.median(),
             "min/rep": g.timing.map(lambda t: t["total"]).mean() / 60}
        if k > 0:
            gain = 2 * (g.ll_at_truth - g.ll_kappa0)
            r.update({"AUC LR": auc(g.lr, null.lr) if len(null) else np.nan,
                      "AUC score": auc(g.score_z, null.score_z) if len(null) else np.nan,
                      "LR rej @emp crit": float((g.lr > crit).mean()),
                      "truth beats k0": float((gain > 0).mean()), "gain med": float(gain.median()),
                      "coverage": g.kappa_covered.mean()})
        out[k] = r
    return pd.DataFrame(out).T


def main(a_path, b_path):
    A, B = load(a_path), load(b_path)
    na, nb = A.study.iloc[0], B.study.iloc[0]
    key = ["N", "kappa_true", "seed"]
    m = A.merge(B, on=key, suffixes=("_a", "_b"))
    print(f"{na}: {len(A)} records, {nb}: {len(B)} records, matched pairs: {len(m)}")
    bad = m[m.deaths_a != m.deaths_b]
    print(f"cohort check: deaths agree in {len(m) - len(bad)} of {len(m)} pairs"
          + (f"  MISMATCH in {len(bad)} -> cohorts are NOT the same" if len(bad) else ""))
    if not len(m):
        return
    # restrict both to the matched replicates so the arms are compared on the same cohorts
    sel = m[key]
    A2, B2 = A.merge(sel, on=key), B.merge(sel, on=key)
    with pd.option_context("display.width", 220, "display.max_columns", 40, "display.precision", 3):
        for name, d in ((na, A2), (nb, B2)):
            print(f"\n== {name} (on matched replicates)")
            print(arm_stats(d).to_string())
        print(f"\n== paired differences {nb} - {na}")
        for k, g in m.groupby("kappa_true"):
            dlr = g.lr_b - g.lr_a
            dk = g.ts_kappa_b - g.ts_kappa_a
            print(f"kappa {k:g} ({len(g)} pairs): LR diff median {dlr.median():+.3f} "
                  f"(B > A in {(dlr > 0).sum()}/{len(g)}), kappa-hat diff median {dk.median():+.3f}, "
                  f"LR reject A/B/both {int((g.p_kappa_a < .05).sum())}/{int((g.p_kappa_b < .05).sum())}/"
                  f"{int(((g.p_kappa_a < .05) & (g.p_kappa_b < .05)).sum())}")
            if k > 0:
                ga = 2 * (g.ll_at_truth_a - g.ll_kappa0_a)
                gb = 2 * (g.ll_at_truth_b - g.ll_kappa0_b)
                print(f"   gain at true kappa (2 dll vs kappa = 0): median {ga.median():.3f} -> {gb.median():.3f}, "
                      f"paired diff median {(gb - ga).median():+.3f} (B > A in {(gb > ga).sum()}/{len(g)})")


if __name__ == "__main__":
    main(*sys.argv[1:3])
