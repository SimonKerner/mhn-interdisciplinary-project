"""Phase-0 data checks (WP1, CRISP-DM data understanding; input for gate G1).

Generic, testable pieces behind ``scripts/phase0_checks.py``:

* hazard over time: crude death rates per piece and a log-linear trend of the hazard in time
  (piecewise-exponential Poisson GLM on (start, stop] split data), optionally adjusted. A hazard that
  rises with time since diagnosis is why the sMHN has a piecewise baseline: with a constant baseline the
  rise is absorbed by kappa (notes: 67-99 % false positives for kappa > 0).
* Cox summaries, including the "reverse" Cox model with censoring as the event (check B3: does the chance
  of being censored depend on covariates or genotype? Dependent censoring biases every model alike, but
  it changes what the censoring weights of Uno's C and the Brier score have to model).
* event frequencies by group (collection type, tissue source site, sub-cohort) with Fisher's exact test
  (2 groups) or a permutation chi-square test (more groups) and Benjamini-Hochberg q-values (check B4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------------------------------
# hazard over time
# --------------------------------------------------------------------------------------------------
def split_person_time(time, event, cuts, horizon: float | None = None) -> pd.DataFrame:
    """(start, stop] split: one row per patient and piece in which the patient is at risk.

    Columns: patient (row position), piece, start, stop (end of the piece, capped at ``horizon``),
    exposure (years at risk in the piece) and death (1 if the patient died in this piece). Follow-up beyond
    ``horizon`` is censored there.
    """
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    if horizon is not None:
        event = np.where(time > horizon, 0, event)
        time = np.minimum(time, horizon)
    cuts = np.asarray(cuts, float)
    if cuts[0] != 0.0 or np.any(np.diff(cuts) <= 0):
        raise ValueError("cuts must start at 0 and increase strictly")
    ends = np.r_[cuts[1:], np.inf if horizon is None else float(horizon)]
    parts = []
    for m, (a, b) in enumerate(zip(cuts, ends)):
        if b <= a:
            break
        at = np.flatnonzero(time > a)
        if len(at) == 0:
            break
        parts.append(pd.DataFrame({
            "patient": at, "piece": m, "start": a, "stop": b,
            "exposure": np.minimum(time[at], b) - a,
            "death": ((event[at] == 1) & (time[at] <= b)).astype(int),
        }))
    return pd.concat(parts, ignore_index=True)


def hazard_by_piece(time, event, cuts, horizon: float | None = None) -> pd.DataFrame:
    """Deaths, person-years and the crude death rate per piece, with exact Poisson 95% intervals."""
    sp = split_person_time(time, event, cuts, horizon)
    g = sp.groupby("piece").agg(start=("start", "first"), stop=("stop", "first"), at_risk=("patient", "size"),
                                deaths=("death", "sum"), person_years=("exposure", "sum")).reset_index()
    d = g["deaths"].to_numpy()
    py = g["person_years"].to_numpy()
    g["rate"] = d / py
    g["rate_lo"] = np.where(d > 0, stats.chi2.ppf(0.025, 2 * d) / 2, 0.0) / py
    g["rate_hi"] = stats.chi2.ppf(0.975, 2 * (d + 1)) / 2 / py
    return g


def hazard_trend(time, event, cuts, horizon: float | None = None, covariates: pd.DataFrame | None = None) -> dict:
    """Log-linear trend of the death hazard in time since diagnosis.

    Poisson GLM on the split data: deaths ~ const + beta * t_mid + covariates, offset log(exposure), where
    t_mid is the midpoint of the piece, the same for every patient in it (a per-patient midpoint of the time
    at risk would be smaller for patients who die early in the piece and bias beta towards 0). An open last
    piece uses its start plus the mean exposure. exp(beta) is the hazard ratio per year; the linear model
    is nested in the piecewise one.
    Also reported: the likelihood-ratio test of a free piecewise baseline against the linear trend (is the
    trend an adequate summary?). ``covariates`` (numeric; dummies for categories) are per patient.
    """
    import statsmodels.api as sm

    sp = split_person_time(time, event, cuts, horizon)
    width = (sp["stop"] - sp["start"]).to_numpy()
    open_width = 2.0 * sp.groupby("piece")["exposure"].transform("mean").to_numpy()
    t_mid = sp["start"].to_numpy() + np.where(np.isfinite(width), width, open_width) / 2.0
    cov = None
    if covariates is not None and covariates.shape[1] > 0:
        cov = covariates.reset_index(drop=True).iloc[sp["patient"].to_numpy()].reset_index(drop=True)
        cov = cov.astype(float)
    offset = np.log(sp["exposure"].to_numpy())
    y = sp["death"].to_numpy()

    def design(trend: bool):
        parts = [pd.Series(1.0, index=sp.index, name="const")]
        if trend:
            parts.append(pd.Series(t_mid, name="trend_per_year"))
        else:
            parts.append(pd.get_dummies(sp["piece"], prefix="piece", drop_first=True, dtype=float))
        if cov is not None:
            parts.append(cov)
        return pd.concat(parts, axis=1)

    lin = sm.GLM(y, design(True), family=sm.families.Poisson(), offset=offset).fit()
    pw = sm.GLM(y, design(False), family=sm.families.Poisson(), offset=offset).fit()
    b = float(lin.params["trend_per_year"])
    se = float(lin.bse["trend_per_year"])
    df_extra = int(sp["piece"].nunique()) - 2
    lr = max(2.0 * (pw.llf - lin.llf), 0.0)
    return {
        "hr_per_year": float(np.exp(b)),
        "ci95": [float(np.exp(b - 1.959964 * se)), float(np.exp(b + 1.959964 * se))],
        "p_value": float(lin.pvalues["trend_per_year"]),
        "deaths": int(y.sum()),
        "person_years": float(sp["exposure"].sum()),
        "adjusted_for": [] if cov is None else list(cov.columns),
        "nonlinearity_lr": float(lr),
        "nonlinearity_df": df_extra,
        "nonlinearity_p": float(stats.chi2.sf(lr, df_extra)) if df_extra > 0 else float("nan"),
    }


# --------------------------------------------------------------------------------------------------
# Cox summaries (B2, B3)
# --------------------------------------------------------------------------------------------------
def cox_summary(df: pd.DataFrame, duration_col: str = "time", event_col: str = "event", *, strata=None,
                penalizer: float = 0.0) -> dict:
    """Cox model (lifelines): hazard ratios with 95% CI and Wald p, and the global likelihood-ratio test."""
    from lifelines import CoxPHFitter

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(df, duration_col, event_col, strata=strata)
    s = cph.summary
    table = pd.DataFrame({
        "hr": s["exp(coef)"], "hr_lo": s["exp(coef) lower 95%"], "hr_hi": s["exp(coef) upper 95%"], "p": s["p"],
    })
    lrt = cph.log_likelihood_ratio_test()
    return {
        "n": int(len(df)), "events": int(df[event_col].sum()),
        "table": table,
        "global_lr": float(lrt.test_statistic), "global_df": int(lrt.degrees_freedom),
        "global_p": float(lrt.p_value),
    }


def reverse_cox(df: pd.DataFrame, duration_col: str = "time", event_col: str = "event", **kw) -> dict:
    """Check B3: Cox model of the censoring time (censoring = event, deaths censor the censoring)."""
    d = df.copy()
    d[event_col] = 1 - d[event_col].astype(int)
    return cox_summary(d, duration_col, event_col, **kw)


# --------------------------------------------------------------------------------------------------
# event frequencies by group (B4)
# --------------------------------------------------------------------------------------------------
def _chi2_stat(x, codes, n_groups):
    """Pearson chi-square of the n_groups x 2 table of a 0/1 vector against group codes (vectorized over
    rows of ``codes`` when it is 2-D)."""
    codes = np.atleast_2d(codes)
    R, N = codes.shape
    flat = (codes + n_groups * np.arange(R)[:, None]).ravel()
    pos = np.bincount(flat, weights=np.tile(x, R), minlength=R * n_groups).reshape(R, n_groups)
    tot = np.bincount(codes[0], minlength=n_groups).astype(float)          # group sizes: same in every row
    p = x.mean()
    exp_pos, exp_neg = tot * p, tot * (1 - p)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(exp_pos > 0, (pos - exp_pos) ** 2 / exp_pos, 0.0) + \
            np.where(exp_neg > 0, ((tot - pos) - exp_neg) ** 2 / exp_neg, 0.0)
    return c.sum(axis=1)


def frequency_by_group(events: pd.DataFrame, group: pd.Series, *, min_size: int = 10, n_perm: int = 10000,
                       seed: int = 0) -> pd.DataFrame:
    """Frequency of every 0/1 event column per group, with a test of equal frequencies.

    Groups smaller than ``min_size`` are pooled into "other"; patients with a missing group are dropped.
    Two groups: Fisher's exact test (two-sided). More groups: Pearson chi-square with a permutation p-value
    (``n_perm`` relabellings, so sparse tables are fine). q: Benjamini-Hochberg over the events.
    """
    from statsmodels.stats.multitest import multipletests

    g = group.reindex(events.index)
    ok = g.notna()
    ev, g = events[ok], g[ok].astype(str)
    sizes = g.value_counts()
    small = sizes.index[sizes < min_size]
    if len(small) > 0 and len(sizes) - len(small) >= 1:
        g = g.where(~g.isin(small), "other")
    levels = list(g.value_counts().index)
    codes = g.map({v: i for i, v in enumerate(levels)}).to_numpy()
    G = len(levels)
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(codes) for _ in range(n_perm)]) if G > 2 else None
    rows = []
    for col in ev.columns:
        x = ev[col].to_numpy().astype(float)
        freq = {lev: float(x[codes == i].mean()) for i, lev in enumerate(levels)}
        if x.sum() == 0 or x.sum() == len(x):
            p = 1.0
        elif G == 2:
            a = int(x[codes == 0].sum())
            b = int((codes == 0).sum()) - a
            c = int(x[codes == 1].sum())
            d = int((codes == 1).sum()) - c
            p = float(stats.fisher_exact([[a, b], [c, d]])[1])
        else:
            obs = _chi2_stat(x, codes, G)[0]
            null = _chi2_stat(x, perms, G)
            p = float((1 + np.sum(null >= obs - 1e-12)) / (n_perm + 1))
        rows.append({"event": col, "overall": float(x.mean()), **{f"freq[{k}]": v for k, v in freq.items()},
                     "p": p})
    out = pd.DataFrame(rows).set_index("event")
    out["q_bh"] = multipletests(out["p"].to_numpy(), method="fdr_bh")[1] if len(out) else []
    out.attrs["group_sizes"] = {k: int(v) for k, v in g.value_counts().items()}
    return out


def adjusted_odds_ratios(events: pd.DataFrame, exposure: pd.Series, covariates: pd.DataFrame) -> pd.DataFrame:
    """Per event: logistic regression event ~ exposure (0/1) + covariates; odds ratio of the exposure with
    95% Wald CI and p, and BH q over the events. Patients with a missing exposure are dropped. Used to see
    whether a frequency difference between groups (e.g. collection type) is explained by case mix (stage)."""
    import statsmodels.api as sm
    from statsmodels.stats.multitest import multipletests

    ok = exposure.notna()
    X = sm.add_constant(pd.concat([exposure[ok].astype(float).rename("exposure"),
                                   covariates.loc[ok].astype(float)], axis=1))
    rows = []
    for col in events.columns:
        m = sm.Logit(events.loc[ok, col].astype(float), X).fit(disp=0)
        lo, hi = m.conf_int().loc["exposure"]
        rows.append({"event": col, "or": float(np.exp(m.params["exposure"])), "or_lo": float(np.exp(lo)),
                     "or_hi": float(np.exp(hi)), "p": float(m.pvalues["exposure"])})
    out = pd.DataFrame(rows).set_index("event")
    out["q_bh"] = multipletests(out["p"].to_numpy(), method="fdr_bh")[1]
    return out
