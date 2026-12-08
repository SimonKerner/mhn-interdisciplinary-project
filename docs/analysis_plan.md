# Analysis plan (gate G1): to be frozen before any model comparison

Status: **DRAFT, nothing frozen yet.** Fill in, agree with the supervisor, then record date and names below.
The values in `configs/cohorts.toml` are the proposals referred to here.

| Item | Proposal | Decision |
| --- | --- | --- |
| Endpoint TCGA-LUAD | overall survival from diagnosis (TCGA-CDR); PFS, DSS as sensitivity | |
| Endpoint METABRIC ER+ | overall survival; breast-cancer-specific as secondary? (open question) | |
| Horizons | 3 and 5 years | |
| Exclusions TCGA-LUAD | outside PanCanAtlas freeze, OS <= 0, neoadjuvant treatment, prior malignancy (main analysis) | |
| Exclusions METABRIC | ER negative (IHC), no survival, tumour not profiled, NPI missing | |
| Events | <= 10 per cohort, frequency >= 5 %, from the candidate driver lists | |
| Covariates on the death rate | age (per 10 years); sex (TCGA-LUAD) | |
| Strata (baseline) | TCGA-LUAD: stage I / II / III / IV. METABRIC: NPI good / moderate / poor (stage missing for 371 of 1,444) | |
| Baseline cuts (years) | LUAD 0, 0.5, 1, 2, 3; METABRIC 0, 1, 2, 3, 5, 10 | |
| Stage-1 network | oMHN with `mhn`, in-fold genotypes, penalty `SYM_SPARSE` (see implementation notes, finding 2), lambda by inner CV | |
| kappa | bounded [0, 2] per year; grid 0, 0.05, 0.1, 0.25, 0.5 + profile likelihood | |
| Folds | patient level, 5 folds x 10 repeats, stratified by event and stratum, seed 20261208 | |
| Primary metric (RQ1) | Uno's C at 3 and 5 years; non-inferiority margin 0.02 vs best Cox (to agree) | |
| Secondary | integrated Brier score to 5 years, calibration at 3 years, held-out log-likelihood (full-likelihood models) | |

## Cohort numbers from Phase 0 (8 Dec 2026, `scripts/phase0_cohorts.py`, cBioPortal datahub)

TCGA-LUAD (`luad_tcga_pan_can_atlas_2018`): 566 -> 502 in freeze -> 489 OS > 0 -> 486 no neoadjuvant ->
402 no prior malignancy -> 402 profiled -> **391** with age, sex and stage; 138 deaths; median follow-up 2.5 y;
stage I/II/III/IV = 213/91/64/23. (Mutation table not yet downloaded: copy-number events only so far.)

METABRIC ER+ (`brca_metabric`): 2,509 -> 1,817 ER+ (IHC) -> 1,498 with survival -> 1,445 profiled ->
**1,444** with age and NPI; 847 deaths (any cause); median follow-up 16.7 y; NPI good/moderate/poor =
583/743/118. Events by the >= 5 % rule: PIK3CA mut, MYC amp, TP53 mut, CCND1 amp, ZNF703 amp, GATA3 mut,
FGFR1 amp, KMT2C mut, MAP3K1 mut, ERBB2 amp.

## Sign-off

Frozen on: ____  by: ____ (student), ____ (supervisor)
