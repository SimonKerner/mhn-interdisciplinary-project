# Analysis plan (gate G1): to be frozen before any model comparison

Status: **DRAFT, nothing frozen yet.** Fill in, agree with the supervisor, then record date and names below.
The values in `configs/cohorts.toml` are the proposals referred to here.

| Item | Proposal | Decision |
| --- | --- | --- |
| Endpoint TCGA-LUAD | overall survival from diagnosis (TCGA-CDR); PFS, DSS as sensitivity | |
| Endpoint METABRIC ER+ | overall survival with an additive background hazard for other-cause deaths (review 3.6; 410 of 847 deaths); breast-cancer-specific as sensitivity (open question) | |
| Horizons | 3 and 5 years | |
| Exclusions TCGA-LUAD | outside PanCanAtlas freeze, OS <= 0, neoadjuvant treatment, prior malignancy (main analysis) | |
| Exclusions METABRIC | ER negative (IHC), no survival, tumour not profiled, NPI missing | |
| Events | <= 10 per cohort, frequency >= 5 %, from the candidate driver lists | |
| Covariates on the death rate | age (per 10 years); sex (TCGA-LUAD) | |
| Strata (baseline) | TCGA-LUAD: stage I / II / III / IV. METABRIC: NPI good / moderate / poor (stage missing for 371 of 1,444) | |
| Baseline cuts (years) | LUAD 0, 0.5, 1, 2, 3; METABRIC 0, 1, 2, 3, 5, 10 | |
| Baseline shape | LUAD shared: stage level + time shape + stage I x first year (8 parameters instead of 19; review 3.4). METABRIC stratified (17) | |
| Stage-1 network | oMHN with `mhn`, in-fold genotypes, penalty `SYM_SPARSE` (see implementation notes, finding 2), lambda by inner CV | |
| kappa | bounded [0, 2] per year; grid 0, 0.05, 0.1, 0.25, 0.5 + profile likelihood | |
| Folds | patient level, 5 folds x 10 repeats, stratified by event and stratum, seed 20261208 | |
| Primary metric (RQ1) | proposed after the review (3.3): IPCW Brier score at 3 and 5 years and IBS to 5 years (proper scoring rules), margin to agree; previously Uno's C with margin 0.02 | |
| Secondary | Uno's C and time-dependent AUC at 3 and 5 years (risk = 1 - S(tau) for every model), calibration at 3 years (slope, ICI), held-out log-likelihood (full-likelihood models) | |
| Censoring weights | reverse KM stratified by collection type (TCGA-LUAD) / sub-cohort (METABRIC) | |
| Reporting | TRIPOD+AI (Collins et al. 2024) instead of TRIPOD 2015 | |

## Cohort numbers from Phase 0 (8 Dec 2026, `scripts/phase0_cohorts.py`, cBioPortal datahub)

TCGA-LUAD (`luad_tcga_pan_can_atlas_2018`): 566 -> 502 in freeze -> 489 OS > 0 -> 486 no neoadjuvant ->
402 no prior malignancy -> 402 profiled -> **391** with age, sex and stage; 138 deaths; median follow-up 2.5 y;
stage I/II/III/IV = 213/91/64/23. Events by the >= 5 % rule (9 Dec, with the mutation table): TP53 mut,
KRAS mut, KEAP1 mut, CDKN2A del, STK11 mut, NKX2-1 amp, TERT amp, EGFR mut, NF1 mut, SMARCA4 mut
(next: ATM mut 8.7 %, MYC amp 8.2 %, PTPRD del 7.7 %, BRAF mut 7.4 %).

METABRIC ER+ (`brca_metabric`): 2,509 -> 1,817 ER+ (IHC) -> 1,498 with survival -> 1,445 profiled ->
**1,444** with age and NPI; 847 deaths (any cause); median follow-up 16.7 y; NPI good/moderate/poor =
583/743/118. Events by the >= 5 % rule: PIK3CA mut, MYC amp, TP53 mut, CCND1 amp, ZNF703 amp, GATA3 mut,
FGFR1 amp, KMT2C mut, MAP3K1 mut, ERBB2 amp.

## Phase-0 checks relevant to the decisions above (9 Dec 2026, `scripts/phase0_checks.py`)

Details: `docs/implementation_notes.md`, finding 7.

- **Baseline:** the death hazard rises with time since diagnosis in both cohorts (TCGA-LUAD x1.21/yr;
  METABRIC ER+ x1.37/yr, not log-linear), so a piecewise baseline is needed (as proposed).
- **Horizons:** in TCGA-LUAD no prospectively collected patient is followed to 5 years (longest 4.4 y); the
  5-year horizon rests on the 210 retrospective patients. Proposal: 3 years primary for TCGA-LUAD, 5 years
  secondary.
- **Censoring:** depends on collection type (TCGA-LUAD) and sub-cohort (METABRIC), i.e. on enrolment time,
  and only weakly on genotype. Proposal: report Uno's C / Brier also with censoring weights stratified by
  collection type / sub-cohort (sensitivity).
- **Events:** CDKN2A del is more frequent in retrospective TCGA-LUAD samples after adjusting for stage and age
  (OR 2.7). Decide: keep CDKN2A del with a sensitivity analysis (collection type as covariate, or without
  CDKN2A del)?

## Sign-off

Frozen on: ____  by: ____ (student), ____ (supervisor)
