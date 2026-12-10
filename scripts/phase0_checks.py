"""Phase 0 / WP1: data checks B1-B4 and the death hazard over time, as input for gate G1.

Run: python scripts/phase0_checks.py [configs/cohorts.toml] [data/raw]
Writes results/phase0_checks.json and results/phase0_checks.md and prints a summary.

B1  time origin (and the biopsy-to-treatment gap, where the tables allow it)
B2  TCGA-LUAD collection type: prospective vs retrospective tissue collection and survival
B3  reverse Cox model: does the censoring time depend on covariates, collection or genotype?
B4  event frequencies by collection type and tissue source site (METABRIC: sub-cohort)
H   death hazard over time since diagnosis (crude yearly rates and log-linear trend, years 0-5)

The events are the ones the frequency rule of ``configs/cohorts.toml`` selects (proposed, frozen at G1).
Nothing here is a decision.
"""
from __future__ import annotations

import json
import sys
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from smhn.data import load_cohort
from smhn.data.cbioportal import read_table
from smhn.metrics import censoring_km_curve, km_curve
from smhn.phase0 import (adjusted_odds_ratios, cox_summary, frequency_by_group, hazard_by_piece, hazard_trend,
                         reverse_cox)

YEARLY = [0.0, 1.0, 2.0, 3.0, 4.0]
HORIZON = 5.0
DAYS_PER_MONTH = 365.25 / 12


def km_at(time, event, t):
    """Kaplan-Meier S(t); None when nobody is followed to t (the estimate is undefined there)."""
    if not np.any(np.asarray(time) >= t):
        return None
    ut, S = km_curve(time, event)
    i = np.searchsorted(ut, t, side="right") - 1
    return round(float(S[i]), 3) if i >= 0 else 1.0


def median_followup(time, event) -> float:
    t, G = censoring_km_curve(time, event)
    below = G <= 0.5
    return float(t[below][0]) if below.any() else float("nan")


def dummies(s: pd.Series, prefix: str, levels) -> pd.DataFrame:
    """0/1 columns for every level but the first (reference)."""
    return pd.DataFrame({f"{prefix}_{v}": (s == v).astype(float) for v in list(levels)[1:]}, index=s.index)


def hazard_block(P, cov) -> dict:
    tab = hazard_by_piece(P.time, P.event, YEARLY, HORIZON)
    return {
        "by_year": tab.round(5).to_dict(orient="records"),
        "trend_unadjusted": hazard_trend(P.time, P.event, YEARLY, HORIZON),
        "trend_adjusted": hazard_trend(P.time, P.event, YEARLY, HORIZON, cov),
    }


def table_records(t: pd.DataFrame) -> dict:
    return {k: {c: round(float(v), 5) for c, v in row.items()} for k, row in t.iterrows()}


def check_luad(cfg, data_root) -> dict:
    study_dir = Path(data_root) / cfg["study"]
    c = load_cohort(cfg, data_root)
    P = c.patients.copy()
    ev = c.select_events(cfg["min_event_frequency"], cfg["max_events"])
    E = c.events.loc[P.index, ev]
    pat = read_table(study_dir / "data_clinical_patient.txt").set_index("PATIENT_ID").loc[P.index]
    smp = read_table(study_dir / "data_clinical_sample.txt").set_index("SAMPLE_ID").loc[P.SAMPLE_ID]
    smp.index = P.index
    P["retrospective"] = smp.TISSUE_PROSPECTIVE_COLLECTION_INDICATOR.map({"No": 1.0, "Yes": 0.0})
    P["site"] = smp.TISSUE_SOURCE_SITE
    stage = dummies(P.stage_group, "stage", cfg["stratum_levels"])
    out = {"patients": int(len(P)), "deaths": int(P.event.sum()), "events": ev}

    # B1: time origin
    d0 = pat.DAYS_TO_INITIAL_PATHOLOGIC_DIAGNOSIS
    alive = P.event == 0
    gap = (pat.OS_MONTHS[alive] * DAYS_PER_MONTH - pat.DAYS_LAST_FOLLOWUP[alive]).abs()
    out["B1_time_origin"] = {
        "days_to_initial_pathologic_diagnosis_eq_0": int((d0 == 0).sum()),
        "days_to_initial_pathologic_diagnosis_missing": int(d0.isna().sum()),
        "censored_with_days_last_followup": int(gap.notna().sum()),
        "censored_max_abs_diff_days_OS_vs_last_followup": float(gap.max()) if gap.notna().any() else None,
        "note": ("OS (TCGA-CDR) is measured from the initial pathologic diagnosis. The cBioPortal tables have "
                 "neither treatment-start dates nor days to sample collection, so the biopsy-to-treatment gap "
                 "cannot be checked here (needs the GDC biospecimen and treatment tables)."),
    }

    # H: hazard over time
    out["H_hazard_over_time"] = hazard_block(P, pd.concat([P[["age10", "male"]], stage], axis=1))

    # B2: collection type
    Pc = P[P.retrospective.notna()]
    grp = {}
    for lab, v in (("prospective", 0.0), ("retrospective", 1.0)):
        g = Pc[Pc.retrospective == v]
        grp[lab] = {"patients": int(len(g)), "deaths": int(g.event.sum()),
                    "median_followup_years": round(median_followup(g.time, g.event), 2),
                    "km_S3": km_at(g.time, g.event, 3.0), "km_S5": km_at(g.time, g.event, 5.0),
                    "at_risk_3y": int((g.time > 3.0).sum()), "at_risk_5y": int((g.time > 5.0).sum()),
                    "max_followup_years": round(float(g.time.max()), 2),
                    "stage_counts": g.stage_group.value_counts().to_dict()}
    cox = cox_summary(Pc[["time", "event", "retrospective", "age10", "male", "stage_group"]], strata=["stage_group"])
    out["B2_collection_type"] = {"missing": int(P.retrospective.isna().sum()), "groups": grp,
                                 "cox_os_strata_stage": table_records(cox["table"])}

    # B3: reverse Cox
    df = pd.concat([Pc[["time", "event", "age10", "male", "retrospective"]], stage.loc[Pc.index], E.loc[Pc.index]],
                   axis=1)
    rc = reverse_cox(df)
    out["B3_reverse_cox"] = {"n": rc["n"], "censored": rc["events"], "global_lr": rc["global_lr"],
                             "global_df": rc["global_df"], "global_p": rc["global_p"],
                             "table": table_records(rc["table"])}

    # B4: genotype by collection type and site
    fc = frequency_by_group(E, P.retrospective.map({0.0: "prospective", 1.0: "retrospective"}))
    fs = frequency_by_group(E, P.site, min_size=10, seed=1)
    fa = adjusted_odds_ratios(E, P.retrospective, pd.concat([stage, P[["age10"]]], axis=1))
    out["B4_events_by_collection"] = {"group_sizes": fc.attrs["group_sizes"], "table": table_records(fc),
                                      "or_retrospective_adjusted_stage_age": table_records(fa)}
    out["B4_events_by_site"] = {"group_sizes": fs.attrs["group_sizes"], "table": table_records(fs)}
    return out


def check_metabric(cfg, data_root) -> dict:
    study_dir = Path(data_root) / cfg["study"]
    out = {}
    for endpoint in ("OS", "DSS"):
        c = load_cohort(cfg, data_root, endpoint=endpoint)
        P = c.patients.copy()
        npi = dummies(P.npi_group, "npi", cfg["stratum_levels"])
        out.setdefault("H_hazard_over_time", {})[endpoint] = hazard_block(P, pd.concat([P[["age10"]], npi], axis=1))
        if endpoint == "OS":
            ev = c.select_events(cfg["min_event_frequency"], cfg["max_events"])
            E = c.events.loc[P.index, ev]
            pat = read_table(study_dir / "data_clinical_patient.txt").set_index("PATIENT_ID").loc[P.index]
            P["cohort"] = pat.COHORT.astype("Int64").astype(str)
            out.update({"patients": int(len(P)), "deaths": int(P.event.sum()), "events": ev})
            out["B1_time_origin"] = {"note": ("METABRIC gives survival from diagnosis in months without dates; "
                                              "time origin and the biopsy-to-treatment gap cannot be checked.")}
            levels = sorted(P.cohort.unique())
            coh = dummies(P.cohort, "cohort", levels)
            df = pd.concat([P[["time", "event", "age10"]], npi, coh, E], axis=1)
            rc = reverse_cox(df)
            out["B3_reverse_cox"] = {"n": rc["n"], "censored": rc["events"], "global_lr": rc["global_lr"],
                                     "global_df": rc["global_df"], "global_p": rc["global_p"],
                                     "table": table_records(rc["table"])}
            fc = frequency_by_group(E, P.cohort)
            out["B4_events_by_cohort"] = {"group_sizes": fc.attrs["group_sizes"], "table": table_records(fc)}
            out["followup_by_cohort"] = {
                k: {"patients": int(len(g)), "deaths": int(g.event.sum()),
                    "median_followup_years": round(median_followup(g.time, g.event), 2)}
                for k, g in P.groupby("cohort")}
    return out


def fmt_trend(t):
    return (f"x{t['hr_per_year']:.3f}/yr (95% CI {t['ci95'][0]:.3f}-{t['ci95'][1]:.3f}, p = {t['p_value']:.3g}); "
            f"piecewise vs linear p = {t['nonlinearity_p']:.3g}")


def significant(table: dict, key="q_bh", level=0.05):
    return [k for k, r in table.items() if r[key] < level]


def report(res) -> str:
    L = ["# Phase-0 data checks (generated by scripts/phase0_checks.py)", ""]
    lu, mb = res["tcga_luad"], res["metabric_er_pos"]
    L += ["## TCGA-LUAD", f"{lu['patients']} patients, {lu['deaths']} deaths; events: {', '.join(lu['events'])}", ""]
    b1 = lu["B1_time_origin"]
    L += [f"**B1 time origin.** Days to initial pathologic diagnosis = 0 for "
          f"{b1['days_to_initial_pathologic_diagnosis_eq_0']} of {lu['patients']} patients. Censored patients: OS "
          f"and days to last follow-up differ by at most {b1['censored_max_abs_diff_days_OS_vs_last_followup']:.1f} "
          f"days. {b1['note']}", ""]
    h = lu["H_hazard_over_time"]
    L += ["**Hazard over time (OS, years 0-5).**", "",
          "| Year | At risk | Deaths | Person-years | Rate per year (95% CI) |", "|---|---|---|---|---|"]
    for r in h["by_year"]:
        L.append(f"| {r['start']:.0f}-{r['stop']:.0f} | {r['at_risk']} | {r['deaths']} | {r['person_years']:.1f} | "
                 f"{r['rate']:.3f} ({r['rate_lo']:.3f}-{r['rate_hi']:.3f}) |")
    L += ["", f"Trend, unadjusted: {fmt_trend(h['trend_unadjusted'])}.",
          f"Trend, adjusted for age, sex and stage: {fmt_trend(h['trend_adjusted'])}.", ""]
    b2 = lu["B2_collection_type"]
    g = b2["groups"]
    hr = b2["cox_os_strata_stage"]["retrospective"]
    L += [f"**B2 collection type.** Prospective {g['prospective']['patients']} ({g['prospective']['deaths']} deaths, "
          f"median follow-up {g['prospective']['median_followup_years']} y, S(3 y) {g['prospective']['km_S3']}); "
          f"retrospective {g['retrospective']['patients']} ({g['retrospective']['deaths']} deaths, median follow-up "
          f"{g['retrospective']['median_followup_years']} y, S(3 y) {g['retrospective']['km_S3']}); "
          f"{b2['missing']} unknown. Longest prospective follow-up {g['prospective']['max_followup_years']} y "
          f"({g['prospective']['at_risk_3y']} at risk at 3 y, {g['prospective']['at_risk_5y']} at 5 y). Stage I share: "
          f"prospective {g['prospective']['stage_counts'].get('I', 0) / g['prospective']['patients']:.0%}, "
          f"retrospective {g['retrospective']['stage_counts'].get('I', 0) / g['retrospective']['patients']:.0%}. "
          f"Cox HR retrospective vs prospective (age, sex, stratified by stage): "
          f"{hr['hr']:.2f} ({hr['hr_lo']:.2f}-{hr['hr_hi']:.2f}), p = {hr['p']:.3g}.", ""]
    b3 = lu["B3_reverse_cox"]
    sig = [k for k, r in b3["table"].items() if r["p"] < 0.05]
    L += [f"**B3 reverse Cox** (censoring as event; age, sex, stage, collection type, events): global LR "
          f"{b3['global_lr']:.1f} on {b3['global_df']} df, p = {b3['global_p']:.3g}. Terms with p < 0.05: "
          + (", ".join(f"{k} (HR {b3['table'][k]['hr']:.2f}, p = {b3['table'][k]['p']:.3g})" for k in sig) or "none")
          + ".", ""]
    for key, lab in (("B4_events_by_collection", "collection type"), ("B4_events_by_site", "tissue source site")):
        b4 = lu[key]
        s = significant(b4["table"])
        low_p = min(b4["table"].items(), key=lambda kv: kv[1]["p"])
        L.append(f"**B4 events by {lab}** ({len(b4['group_sizes'])} groups): events with BH q < 0.05: "
                 f"{', '.join(s) if s else 'none'}; smallest p: {low_p[0]} (p = {low_p[1]['p']:.3g}, "
                 f"q = {low_p[1]['q_bh']:.3g}).")
        if "or_retrospective_adjusted_stage_age" in b4:
            fa = b4["or_retrospective_adjusted_stage_age"]
            s = [k for k, r in fa.items() if r["q_bh"] < 0.05]
            L.append("Adjusted for stage and age (logistic), events with q < 0.05: "
                     + (", ".join(f"{k} (OR retrospective {fa[k]['or']:.2f}, {fa[k]['or_lo']:.2f}-{fa[k]['or_hi']:.2f}, "
                                  f"p = {fa[k]['p']:.2g})" for k in s) or "none") + ".")
    L += ["", "## METABRIC ER+", f"{mb['patients']} patients, {mb['deaths']} deaths (any cause); events: "
          f"{', '.join(mb['events'])}", "", f"**B1.** {mb['B1_time_origin']['note']}", ""]
    for ep in ("OS", "DSS"):
        h = mb["H_hazard_over_time"][ep]
        L += [f"**Hazard over time ({ep}, years 0-5).** Yearly rates: "
              + ", ".join(f"{r['rate']:.3f}" for r in h["by_year"])
              + f". Trend unadjusted: {fmt_trend(h['trend_unadjusted'])}. Adjusted for age and NPI group: "
              f"{fmt_trend(h['trend_adjusted'])}.", ""]
    b3 = mb["B3_reverse_cox"]
    sig = [k for k, r in b3["table"].items() if r["p"] < 0.05]
    L += [f"**B3 reverse Cox** (age, NPI group, sub-cohort, events): global LR {b3['global_lr']:.1f} on "
          f"{b3['global_df']} df, p = {b3['global_p']:.3g}. Terms with p < 0.05: "
          + (", ".join(f"{k} (HR {b3['table'][k]['hr']:.2f})" for k in sig) or "none") + ".", "",
          "Follow-up by sub-cohort: " + "; ".join(f"cohort {k}: {v['patients']} patients, median follow-up "
                                                  f"{v['median_followup_years']} y"
                                                  for k, v in mb["followup_by_cohort"].items()) + ".", ""]
    b4 = mb["B4_events_by_cohort"]
    s = significant(b4["table"])
    L.append(f"**B4 events by sub-cohort** ({len(b4['group_sizes'])} groups): events with BH q < 0.05: "
             f"{', '.join(s) if s else 'none'}.")
    return "\n".join(L) + "\n"


def main(cfg_path="configs/cohorts.toml", data_root="data/raw"):
    cfg = tomllib.loads(Path(cfg_path).read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        res = {"tcga_luad": check_luad(cfg["tcga_luad"], data_root),
               "metabric_er_pos": check_metabric(cfg["metabric_er_pos"], data_root)}
    Path("results").mkdir(exist_ok=True)
    Path("results/phase0_checks.json").write_text(json.dumps(res, indent=1, default=str))
    md = report(res)
    Path("results/phase0_checks.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main(*sys.argv[1:3])
