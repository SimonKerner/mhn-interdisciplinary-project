# Implementation notes (8 December 2026)

Status of the IDP plan (`IDP_plan.md` in the Hazard project) in this repository, and what was learned while
implementing it.

## Status by work package

| WP | Plan item | Code | Status |
| --- | --- | --- | --- |
| WP1 | Download cBioPortal studies, record date | `smhn/data/cbioportal.py`, `scripts/download_data.py` | done (manifest with SHA-256 and UTC time) |
| WP1 | Cohort filters, flow chart, endpoint, covariates, strata | `smhn/data/cohorts.py`, `configs/cohorts.toml` | done; choices **proposed**, freeze at G1 |
| WP1 | ~10 events (mut / amp / del, >= 5 %) | `Cohort.select_events` | rule implemented; candidate gene lists proposed |
| WP1 | Folds: patient-level repeated CV, fixed seed | `smhn/folds.py` | done |
| WP1 | Checks B1-B4, hazard over time | (project scripts `phase0_clinical_snapshot.py`, `tcga_collection_check.py`) | to port |
| WP2 | Stage 1 = oMHN with `mhn`, `log_theta[:-1]` | `smhn/progression.py` | done (unrounded, polished) |
| WP2 | sMHN likelihood, piecewise baseline by stratum, kappa >= 0 | `smhn/survival.py` | done |
| WP2 | Exact gradients incl. all of Theta | JAX autodiff through the uniformization | done |
| WP2 | Two-stage and joint estimators, penalties | `smhn/fit.py` | done (L2 / smoothed L1 on beta, mhn penalties on Theta) |
| WP2 | kappa bounds, several starts, grid + profile | `fit_survival`, `profile_kappa`, `profile_interval`, `kappa_lr_test` | done |
| G2 | A1, A2, A3, A5, B1, B2 | `tests/` | **all pass** (see below) |
| WP3 | Simulation with known truth, censoring from reverse KM, frailty | `smhn/simulate.py` | engine done; the simulation study itself is next |
| WP4 | Model ladder, metrics, paired bootstrap | `smhn/baselines.py`, `smhn/metrics.py` | models and metrics done; CV driver and bootstrap next |
| WP5 | Tests, pinned environment, CI | `tests/`, `requirements-lock.txt`, `.github/workflows/tests.yml` | done |

## Acceptance tests (gate G2)

| Test | What | Result |
| --- | --- | --- |
| A1 | gradient of the joint objective (Theta incl. omega, alpha, beta, gamma, log b, kappa) vs central differences | relative error < 1e-6 |
| A2 | survival gradient w.r.t. Theta at kappa = 0 is exactly 0; joint fit at kappa = 0 equals the two-stage fit | 0 exactly; parameters < 1e-6 |
| A3 | engine vs dense `scipy.linalg.expm`, piece by piece, with strata, covariates, events at cuts | < 1e-10 (observed ~2e-15) |
| A5 | collapsed 2^n + 1 states vs Schill's expanded form (death = MHN event n), both effects of death on the genome | < 1e-12 |
| B1 | kappa = 0 vs piecewise-exponential Poisson GLM (statsmodels) on (start, stop] split data, strata and covariates | estimates < 2e-5, log-lik < 1e-8 |
| B2 | kappa = 0 without covariates vs `lifelines.PiecewiseExponentialFitter` | rates < 1e-5, log-lik < 1e-6 |
| mhn | JAX stage-1 score, gradient and penalties (L1, L2, SYM_SPARSE) vs `mhn` 1.2.3 | < 1e-10 |
| metrics | Uno's C, Brier, IBS vs scikit-survival 0.28 | < 1e-12 |

## Findings while implementing

1. **`mhn` stops early.** `train()` rounds Theta to two decimals by default (`round_result=False` is used
   here), and its L-BFGS-B also stops on scipy's default relative `ftol`, which leaves gradients of about
   1e-4. `fit_progression` therefore polishes the solution on the identical objective (re-implemented in JAX,
   equal to 1e-10). Without this, a joint fit moves Theta for purely numerical reasons and A2 fails.

2. **The oMHN's progression rows are not fixed by cross-sectional data.** P(x) of an oMHN depends only on
   theta_ij - omega_j (i != j), so for every event j, adding delta to omega_j and to all theta_ij (i != j)
   leaves the likelihood unchanged; only the penalty decides. The survival model uses exactly these rows
   after diagnosis, so predictions at kappa > 0 depend on the choice. With `mhn`'s default **L1** penalty the
   penalty is flat along this direction whenever the number of events n is **even** (median of n values):
   in a test with n = 4 the fitted network slid by 0.39 for an objective change of 7e-7, and the 3-year
   survival at kappa = 0.5 moved from 0.254 to 0.245. With n odd, or with `SYM_SPARSE`, the solution was
   unique. The plan has about 10 events (even). **Proposal:** use `SYM_SPARSE` for stage 1 (`configs/cohorts.toml`),
   report a sensitivity analysis, and discuss with the supervisor. Joint training can add information along
   this direction when kappa > 0 (relevant to RQ2). Test: `tests/test_crosssection.py::test_omhn_ridge_...`.

3. **TCGA-LUAD is smaller after the plan's exclusions.** The proposal's 501 patients / 181 deaths are before
   exclusions. PanCanAtlas freeze, OS > 0, no neoadjuvant treatment, **no prior malignancy (-84)**,
   profiled tumour and complete covariates leave **391 patients / 138 deaths** (median follow-up 2.5 years).
   METABRIC ER+ reproduces the plan: 1,498 with survival, 1,444 after profiling and NPI, 847 deaths,
   median follow-up 16.7 years. Stage is missing for 371 of these, so NPI groups are proposed as strata.

4. **Download location moved (9 Dec 2026).** cBioPortal's study archives are now served from
   `datahub.assets.cbioportal.org`; the former S3 bucket answers 403 and the GitHub LFS path 404. With the
   archive (`--method tarball`, the default; LUAD archive dated 27 Oct 2026) the 232 MB TCGA-LUAD
   `data_mutations.txt` loads. Cohort counts are unchanged (391 / 138 and 1,444 / 847). TCGA-LUAD events by
   the >= 5 % rule, capped at 10: TP53 mut 52 %, KRAS mut 30 %, KEAP1 mut 18 %, CDKN2A del 17 %, STK11 mut
   14 %, NKX2-1 amp 13 %, TERT amp 13 %, EGFR mut 13 %, NF1 mut 11 %, SMARCA4 mut 9 %; just below the cap:
   ATM mut 8.7 %, MYC amp 8.2 %, PTPRD del 7.7 %, BRAF mut 7.4 %.

5. **Numerics.** The uniformization engine chooses the number of terms for every grid step from
   Lam * dt so that the omitted Poisson tail is < 1e-13, refuses (rather than silently truncating) when rates
   are absurd, and the optimizer backtracks from such trial points. Patients are processed in chunks sorted
   by follow-up, and grid steps after a chunk's last follow-up are skipped.

6. **Speed at the IDP's size** (n = 10 events = 1,024 states, N = 500, 4 strata x 5 pieces, 2 vCPUs, see
   `scripts/benchmark_engine.py`): log-likelihood about 0.2 s; value + gradient 1.5 s (2.5 s including
   Theta), up to ~3 s when kappa is large (the uniformization rate grows with kappa). A fit at kappa = 0 takes
   about 1 minute; a two-stage fit with free kappa about 6 minutes per start (~110 evaluations). In that
   simulated 500-patient cohort (true kappa 0.25) the free estimate went to 1.25, in line with the known weak
   identification of kappa at this size. Repeated CV over 50 folds is therefore an overnight job per model;
   folds are independent and can run in parallel processes, and the kappa grid (<= 0.5) is cheaper than free
   kappa. Optimizations already in: structured Q products, per-step number of terms, chunks sorted by
   follow-up with skipped steps, "sticky" K to avoid recompiling. A possible further step, if needed, is a
   rational (CRAM-type) approximation of exp(hA): A is triangular with a real non-positive spectrum, so its
   shifted solves are exact in n + 1 Jacobi sweeps and the cost would no longer grow with kappa.

## Next steps (proposed order)

1. G1 with the supervisor: endpoint, horizons, candidate genes and events, strata (NPI vs stage in METABRIC),
   stage-1 penalty (finding 2), baseline cuts; then fill in `docs/analysis_plan.md`.
2. ~~Download the TCGA-LUAD tarball (mutations) and rerun `scripts/phase0_cohorts.py`.~~ Done 9 Dec (finding 4).
3. Port Phase-0 checks B1-B4 into `scripts/`.
4. WP3 simulation study (`scripts/` + `smhn.simulate`): bias of beta, coverage of the kappa interval, power
   curve 500-2,000 patients, behaviour at kappa = 0, both estimators (gate G3).
5. WP4: CV driver over the model ladder with paired bootstrap CIs.
