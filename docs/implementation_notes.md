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
| WP1 | Checks B1-B4, hazard over time | `smhn/phase0.py`, `scripts/phase0_checks.py` | done 9 Dec (re-implemented; finding 7) |
| WP2 | Stage 1 = oMHN with `mhn`, `log_theta[:-1]` | `smhn/progression.py` | done (unrounded, polished) |
| WP2 | sMHN likelihood, piecewise baseline by stratum, kappa >= 0 | `smhn/survival.py` | done |
| WP2 | Exact gradients incl. all of Theta | JAX autodiff through the uniformization | done |
| WP2 | Two-stage and joint estimators, penalties | `smhn/fit.py` | done (L2 / smoothed L1 on beta, mhn penalties on Theta) |
| WP2 | kappa bounds, several starts, grid + profile | `fit_survival`, `profile_kappa`, `profile_interval`, `kappa_lr_test` | done |
| G2 | A1, A2, A3, A5, B1, B2 | `tests/` | **all pass** (see below) |
| WP3 | Simulation with known truth, censoring from reverse KM, frailty | `smhn/simulate.py` | engine done |
| WP3 | Simulation study: calibrated truths, replicates, summaries | `smhn/study.py`, `scripts/wp3_simulation.py`, `configs/simulation.toml` | driver done 9 Dec; null, score, power, oracle, power_2000 done (finding 8); oracle_2000, frailty_2000, power_large, prediction and information done 10 Dec (finding 10); metabric done 10 Dec, metabric_oracle running |
| WP4 | Model ladder, metrics, paired bootstrap | `smhn/baselines.py`, `smhn/metrics.py` | models and metrics done (stratified Cox prediction order fixed 9 Dec, risk = 1 - S(tau)); calibration, time-dependent AUC, CV driver and bootstrap next |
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

7. **Phase-0 checks (9 Dec 2026, `scripts/phase0_checks.py`).** Re-implemented from the plan's description
   (the original project scripts were not available); output in `results/phase0_checks.{json,md}`.
   - *Hazard over time (years 0-5, yearly pieces, Poisson GLM).* TCGA-LUAD OS rises x1.21/yr (95% CI
     1.06-1.38, p = 0.005; x1.26 adjusted for age, sex, stage). With the earlier, less filtered cohort (477
     patients, prior malignancy and neoadjuvant kept) it is x1.17/yr, p = 0.008, which reproduces the plan's
     x1.165 (p = 0.009). METABRIC ER+ OS x1.37/yr and breast-cancer death x1.37/yr (x1.40 adjusted, as in the
     plan), and the rise is not log-linear (very low first year: 0.010 deaths per person-year). The piecewise
     baseline stays necessary in both cohorts.
   - *B1 time origin.* TCGA-LUAD: days to initial pathologic diagnosis = 0 for all 391; OS and days to last
     follow-up of censored patients agree within 70 days. The biopsy-to-treatment gap cannot be checked from
     cBioPortal tables (needs GDC biospecimen / treatment data); METABRIC has no dates at all.
   - *B2 collection type (TCGA-LUAD).* 175 prospective, 210 retrospective, 6 unknown. Prospective samples have
     short follow-up (median 1.7 y, longest 4.4 y; nobody at risk at 5 y) and more stage I (63 % vs 47 %), but
     no survival difference (Cox HR retrospective vs prospective 0.95, 0.62-1.44, stratified by stage).
     The 5-year horizon in TCGA-LUAD therefore rests on retrospective patients only.
   - *B3 reverse Cox.* Censoring is driven by enrolment: collection type in TCGA-LUAD (HR 0.16) and
     sub-cohort in METABRIC (HR 0.13-0.67; median follow-up 10.9-21 y by sub-cohort). Weaker associations with
     genotype: TP53 mut in LUAD (HR 1.41, p = 0.015), MAP3K1 mut (0.65, p = 0.002) and ERBB2 amp (1.47,
     p = 0.009) in METABRIC. Uno's C and the Brier score use a marginal censoring KM; a version with censoring
     weights stratified by collection type / sub-cohort is a cheap sensitivity analysis for WP4.
   - *B4 events by group.* CDKN2A deep deletion is more frequent in retrospective LUAD samples (22.9 % vs
     9.7 %; stage- and age-adjusted OR 2.71, 1.48-4.97, BH q = 0.006); no event differs by tissue source site
     (13 groups). In METABRIC, KMT2C mut differs by sub-cohort (q = 0.008). A collection-type effect on a deep
     deletion call may be technical (tumour purity, batch); to discuss, with a sensitivity analysis that adds
     collection type as a covariate or drops CDKN2A del.

8. **WP3 simulation study (9 Dec 2026).** `scripts/wp3_simulation.py calibrate | run <study> | summary`,
   studies in `configs/simulation.toml` (null, coverage, power, power_large, oracle, constant_baseline,
   frailty, metabric; all proposed). Design points:
   - *No real-data survival result is read* (G3): the truth uses the stage-1 network of the real genotypes,
     crude death rates per stratum and piece, resampled covariate/stratum rows and the reverse KM of
     censoring; beta and gamma are fixed literature-sized values, not estimates from the cohorts.
   - *Baseline calibration accounts for selection and censoring.* Dividing the crude rates by the mean risk
     at diagnosis makes later pieces too low, because high-risk patients die first (simulated rates 13-21 %
     below target in a test). `baseline_levels` solves piece by piece for the level that reproduces the
     crude rate under the cohort's own censoring; simulated rates now agree within MC error (< 1.5 %). This
     matters for kappa: the time trend of the hazard is exactly what kappa can absorb.
   - *Genotype and stage are drawn independently* (genotypes from the network, stage with the covariates):
     a simplification; stage is a stratum, so it does not bias beta in the fit.
   - *Speed on an M1 Pro (8 + 2 cores)*, LUAD truth, N = 391, n = 10, K up to 80 terms per step: value +
     gradient 0.43 s; fit at kappa = 0 plus free-kappa fit (70 evaluations) 41 s alone. The XLA flags for
     one thread have no effect in jax 0.7.1: XLA splits large loops over a pool of all cores, and a process
     uses about 3 cores. Parallel replicates therefore saturate early: per pair of fits 41 s with 1 process,
     19.5 s with 4 and 17.8 s with 8 in parallel (each process 3.2x slower than alone; compile time rises
     from 8 s to 33 s per process). Use 6-8 workers and run one study at a time.
   - *Pilot and consistency check (9 Dec, LUAD truth).* At N = 391 kappa is weakly identified: kappa-hat
     1.31, 1.67, 0.00 at kappa = 0 and 0.95, 2.00, 1.49, 0.01, 0.05 at kappa = 0.5; the profile
     log-likelihood varies by only 0.3-3 over [0, 2], 4 of 6 intervals were [0, 2], and beta-hat scatters
     from -1.0 to 1.6 (true 0-0.4). One of three kappa = 0 replicates rejected (p = 0.019); the null study
     decides whether that is chance. At N = 2000 the estimator is on target: with the fitted network
     kappa-hat was 0, 0 (kappa = 0) and 0.41, 0.37 (kappa = 0.5; p = 0.001, 0.007); with the true network
     0.01, 0.005 and 0.24, 0.18, where the profile at 0.5 is only 0.79 and 0.46 below the maximum (cutoff
     1.92). The profile is flat to the right of kappa-hat, so a quadratic standard error misleads. Scale: at
     kappa = 1 the true network gives 4.4 new events per patient-year at diagnosis, so kappa = 0.5 is a
     strong effect; the fitted networks are within a factor 0.97-1.30 of the true speed.
   - *Cost in the pilot (8 processes in parallel).* N = 391 with two starts and a 7-point profile: 16-21 min
     per replicate, because kappa-hat wanders to 1.3-2, where more terms and 2-5x more evaluations are
     needed. N = 2000 with one start and no profile: 6-8 min. Joint fit at N = 391: 6-9 min per replicate
     (converged in 80-100 evaluations).
   - *Design sized for one machine (9 Dec).* Five reductions that keep every measure valid, from about
     60-80 h to about 20-25 h: (1) coverage by test inversion: the 95 % profile interval contains the true
     kappa iff 2 (ll_free - l_p(kappa_true)) <= 3.84, so one fit at the true kappa replaces the 7-9-point
     grid (kept on 20 replicates per scenario for the interval's width); (2) common random numbers: seeds
     depend only on (truth, N, kappa, frailty, replicate), so the oracle, constant-baseline and joint fits
     use the cohorts of null / coverage and their comparisons are paired; the joint study is folded into
     null and coverage (first 50 replicates); (3) replicate numbers from the Monte-Carlo SE each measure
     needs (type-I error 200, coverage and frailty 100, paired comparisons 50, power 30 per point, read off
     a logistic curve over N); (4) kappa within the plan's grid (<= 0.5); two starts at N <= 500, where the
     second start found the global maximum in 1 of 6 pilot replicates, one start at N >= 1000; (5)
     optimizer tolerances gtol 1e-4, ftol 1e-8 in the replicates (library default 1e-5, 1e-10): on two
     pilot replicates kappa-hat agreed to 1e-4 and LR to 4 decimals, with 20 % fewer evaluations.
   - *Two wrong leads on speed (9 Dec).* The first pilot took 5.5-5.9 s per evaluation. Recompilation for
     new per-step term counts was not the cause (11 compiles, 6 s of a 70 s fit on an idle machine); a
     kernel with one term count for all steps and a scan over the steps compiled less but ran 2x slower and
     was dropped. The causes were two pilots running at once (16 processes of ~3 threads on 10 cores) and
     chunks of 256 patients, which padded N = 391 to 512 rows and spilled the stored terms of the backward
     pass out of cache. Equal chunks of at most 64 (7 x 56 rows for N = 391) halved the gradient time
     (0.89 s -> 0.43 s); results are identical.
   - *Null study done (9 Dec, LUAD truth, N = 391, kappa = 0, 200 replicates, 5.5 h).* The two-stage LR test
     rejects too often: 29 of 200 at the 5 % level, 14.5 % (MC SE 2.5 %). The statistic is larger than the
     50:50 chi-squared mixture says: kappa-hat is at 0 in 39 % of replicates (theory 50 %), the 95th
     percentile of LR is 5.70 (theory 2.71), and LR > 3.84 in 10 %. kappa-hat has median 0.02, 90th
     percentile 0.92, and sits at the upper bound 2 in 5 %. The 41 coverage replicates at kappa = 0.25
     (stopped, see below) reject in 14.6 %, no more than at kappa = 0: at N = 391 the LR test has no power
     beyond its excess size. Their intervals cover the true kappa in 38 of 41 only because they are nearly
     uninformative (lower limit 0 in 18 of 20 profiles, upper limit open in 10 of 20).
   - *Why the test fails at N = 391.* Checked on the records, not assumed:
     1. Not the optimizer: where kappa-hat is at 0 the LR is below 4e-5 in all 78 replicates.
     2. Not the stage-1 network: at kappa = 0 the survival model does not use the network, and the stage-1
        estimate depends on the genotypes only. Given the genotypes the null model is correctly specified,
        and the LR has the same asymptotic null distribution for any network; the network only fixes the
        direction of the alternative. (Network error does matter for kappa-hat when kappa > 0; the oracle
        study measures that.)
     3. kappa is identified almost only through TP53. To first order kappa adds kappa t sum_j q_j(x)
        (e^beta_j - 1) to the log hazard: the hazard ratio of an event fades as patients without it acquire
        it. TP53 has by far the fastest rate in the LUAD network (base rate e^0.78 = 2.2, the others at
        most 1.0), so the test asks whether the TP53 hazard ratio fades over follow-up, with 135 deaths and
        21 other parameters. At large kappa the model saturates (patients without TP53 acquire it within
        months) and the alternative changes shape, to an early, transient difference; the LR searches that
        region too: 12 of the 29 rejections have kappa-hat > 1, 5 at the bound 2. There the free fit trades kappa
        against beta: RMSE of beta_TP53 1.69 (bias +0.39) against 0.18 in the kappa = 0 fit; the other betas
        0.36-0.46 against 0.21-0.33.
     4. The profile log-likelihood is often convex at kappa = 0. Its curvature there (the observed efficient
        information) was negative in 4 of the first 6 null cohorts; in one N = 200 cohort the score test
        computed it as -48.1, and the profile itself gave -47.9. A survivor's likelihood averages
        over progression paths, and the log of such an average is convex in kappa; about 65 % of patients are
        censored. The chi-squared mixture needs a concave, near-quadratic profile at 0, which this sample
        size does not give.
     5. Joint fit (50 replicates): median kappa-hat 0.03, log-likelihood +0.95 above two-stage (for 110 more
        network parameters), beta worse (beta_TP53 RMSE 2.59, CDKN2A 1.47), 18 min per replicate on average
        and 4.5 h at most. It adds nothing at this size and was dropped from the remaining studies.
   - *Score test (added 9 Dec, `fit.kappa_score_test`).* Uses only the kappa = 0 fit: the efficient score
     of kappa (patients' scores projected on the other parameters with the observed information) over its
     robust variance, the sum of the patients' squared efficient scores. That variance is always positive;
     the observed-information variance is recorded too (`p_score_obs`, NaN where the curvature is <= 0). It
     tests only the local direction (fading hazard ratios), not the saturated large-kappa shape, and costs
     about one kappa = 0 fit. Checked against the profile: score and curvature agree with a cubic fit of the
     profile at kappa = 0.002-0.006 to within 1 % (test). Every replicate now records both tests.
   - *Score study done (9 Dec, the 200 null cohorts, 52 min).* On the same data, at the 5 % level:
     LR 29 rejections (14.5 %), score test 3 (1.5 %, MC SE 0.9 %); all 3 are also LR rejections, with
     kappa-hat 0.08-0.24. The score test holds its size but is conservative: Z has SD 0.79 instead of 1
     (mean 0.07, 99th percentile 1.71). A sum of squared patients' scores dominated by a few long-followed
     patients overstates the variance of the sum; such self-normalized statistics are known to be too small
     in the tails. The observed curvature at kappa = 0 is <= 0 in 30 % of the cohorts (59 of 200); where it
     is positive, the robust and observed variances agree in the median (ratio 1.0), and the
     observed-information version (no rejection where the curvature is <= 0) rejects in 4.5 % (MC SE 1.5 %),
     but that rule is ad hoc. Next: the power studies show how much power the conservative score test loses.
     If it loses too much, calibrate Z by a parametric bootstrap from the kappa = 0 fit: it needs only
     kappa = 0 fits and score tests, about 1.5 min per sample at N = 391.
   - *Redesign for at most 2-3 h per study (9 Dec, replaces the 20-25 h design).* The full run would have
     taken 25-30 h: the joint fits and profiles dominated (null 5.5 h, coverage on course for about 9 h).
     Changes: the coverage study was stopped after 41 replicates (coverage comes from the kappa > 0 arms of
     the power studies by test inversion); no more joint fits; kappa = 0.1 dropped from the power grid; the
     oracle study moved to N = 500 to pair with power; power split into N = 500, 1,000 and 2,000 (kappa = 0.5
     left out at 2,000); fewer replicates where a paired comparison suffices (constant baseline 30, oracle
     30, METABRIC 20). New: a `smoke` study (about 5 min) and `--reps 2` for development.
   - *Power study done (9 Dec, N = 500, 30 cohorts per kappa, 117 min on 6 workers).* At the 5 % level the
     LR test rejects in 17 % (MC SE 7 %) at kappa = 0, 37 % at 0.25 and 43 % at 0.5: its size is no better
     than at N = 391. The score test rejects in 0, 1 and 0 of 30. Without reference to the nominal level,
     the chance that a kappa > 0 cohort gives a larger statistic than a kappa = 0 cohort (AUC) is 0.65 and
     0.62 for LR, 0.55 and 0.52 for the score; with the kappa = 0 arm's 95th percentile as critical value
     (crude with 30 cohorts) LR rejects in 13 % and 23 %, the score test in 7 % and 10 %. Findings:
     - *The score test does not see kappa.* Mean score 2.9 at kappa = 0, 5.7 at 0.25 and 4.2 at 0.5, against
       a null SD of 19; the curvature at 0 is <= 0 in 30, 43 and 53 % of the cohorts. The likelihood rises
       only away from 0, so the local direction carries almost no signal. A bootstrap calibration would fix
       the size but not the power; the score test stays in the records (0.7 min per cohort) but is not a
       candidate for the primary test.
     - *The limit is information, not the test.* Even the profile at the true kappa beats kappa = 0 in only
       70 % (kappa = 0.25) and 57 % (0.5) of the cohorts, with a median gain of 0.6 and 0.4 in LR units
       (2 x log-likelihood; corrected for two stuck fits at the true kappa, see below; first recorded as 67 %
       and 0.5). No test reaches useful power at N = 500 for kappa <= 0.5. The stage-1 network
       enters only through the alternative (theta-hat error max 0.9 in the median); the oracle study shows
       how much of the loss comes from it.
     - *Estimate.* kappa-hat median 0.21 (true 0.25) and 0.18 (true 0.5), quartiles 0.06-0.56 and 0-0.93, at
       the bound in 20 and 30 %. The profile interval covers the true kappa in 90 % and 87 % (nominal 95 %,
       MC SE 5.5 %).
     - *beta.* RMSE of beta from the kappa = 0 fit 0.21-0.24 in every arm, from the free fit 0.32-0.41: the
       kappa = 0 fit estimates beta better even when kappa = 0.5 is true.
     - Time per cohort: stage 1 3 s, kappa = 0 fit 1.1 min, score 0.7 min, free fit (2 starts) 4-4.7 min,
       fit at the true kappa 2 min.
   - *Oracle study done (9 Dec, the 60 power cohorts at kappa = 0 and 0.5 refitted with the true network,
     89 min on 6 workers of an M3 Pro).* All 60 cohorts match the power study by seed and deaths, and the
     kappa = 0 fits, which do not use the network, agree across the two machines to 2e-5 in log-likelihood.
     Comparison on the same cohorts with `scripts/wp3_paired.py` (estimated network in brackets):
     - *The true network does not recover power.* At kappa = 0.5 the AUC of LR is 0.66 (0.62), LR power at
       the kappa = 0 arm's empirical 95th percentile 27 % (23 %), and the fit at the true kappa beats
       kappa = 0 in 63 % (57 %) with a median gain of 0.58 (0.40) LR units. The paired gain difference is
       +0.19 on average (95 % bootstrap CI -0.14 to 0.52, Wilcoxon p = 0.42; larger with the true network in
       16 of 30), while 80 % power needs an expected LR of about 6-8.
     - *The test hardly depends on the network.* LR with the true and the estimated network correlates 0.94
       (kappa = 0) and 0.92 (0.5) over the cohorts, and the decision at 5 % is the same in 54 of 60. Size is
       no better: 23 % (7 of 30) against 17 % (5 of 30). This was expected, because at kappa = 0 the network
       only sets the direction of the alternative.
     - *Estimate.* kappa-hat median 0.19 (0.18), at the bound 0 in 23 % (30 %); coverage 90 % (87 %). beta from
       the free fit is no better with the true network (RMSE 0.40 against 0.33 at kappa = 0.5; beta_TP53 0.52
       against 0.38), so the kappa-beta trade-off is not caused by network error either. beta from the
       kappa = 0 fit is the same in both arms (RMSE 0.23-0.24).
     - *Consequence.* Estimating the network from larger genotype-only cohorts would not make kappa
       detectable at this size. The limit is the survival information itself; what is left is more patients
       (power_large, power_2000) or genotypes after diagnosis.
   - *Fit at the true kappa stuck in a local optimum (found and fixed 9 Dec).* The coverage fit started only
     from the free fit. Where kappa-hat was at or near the bound 2 and the truth 0.25-0.5, it stopped 11-21
     log-likelihood units low: power replicates 8 and 20 (kappa = 0.25) and oracle replicate 14 (0.5), 3 of
     90 kappa > 0 replicates. It showed in the oracle record, whose fit at kappa = 0.5 lay far below both
     kappa = 0 and kappa-hat. Refitted from the kappa = 0 fit, that cohort's profile rises steadily (+4.4,
     +6.7, +10.6 and +17.9 LR units over kappa = 0 at 0.25, 0.5, 1 and 2). The refits reproduced the recorded
     stage-1 networks and kappa = 0 fits exactly. Coverage changes in none of the three (LR at the truth
     10.9-12.3 after the refit); only the gain at the true kappa does. The three records were patched; the
     old value is kept as `ll_at_truth_original`, and the original files in
     `results/wp3/backup_before_refit/`. `run_replicate` now fits at the true kappa from both the free and
     the kappa = 0 fit and keeps the better (`ll_at_truth_starts`; about 1-2 min more per kappa > 0
     replicate at N = 500).
   - *Second machine (M3 Pro, 6 + 6 cores, 9 Dec).* The pinned environment installs and all tests pass.
     Calibrating LUAD gives a byte-identical `truth_tcga_luad.json` (same SHA-256 as on the M1 Pro, 6 of 6
     runs), and replicates reproduce stage 1 and the kappa = 0 fit, so both machines simulate the same
     cohorts. Two issues: (1) the python.org Python 3.12 has no CA certificates, so the cBioPortal download
     fails with CERTIFICATE_VERIFY_FAILED. Fix: run `Install Certificates.command`, or
     `export SSL_CERT_FILE=$(python -m certifi)` (README). (2) The METABRIC stage-1 CV stopped with a
     ZeroDivisionError inside `mhn` in 4 of 5 full calibrations, and its result is not reproducible; both
     come from `mhn` itself (next entry).
   - *power_2000 done (9 Dec, N = 2,000, 20 cohorts per kappa, 88 min on 6 workers of an M3 Pro, plus one
     replicate rerun after an `mhn` crash, next entry).* At this size the LR test behaves as the theory
     says, and kappa = 0.25 is detectable:
     - *Null (kappa = 0).* The LR test rejects 1 of 20 (5 %, MC SE 4.9 %), and so does the score test.
       kappa-hat is at 0 in 55 % (theory 50 %); the 95th percentile of LR is 1.4 (theory 2.7, crude with 20
       cohorts). The observed curvature at 0 is positive in all 20 cohorts (<= 0 in 30 % at N = 391-500),
       and the score Z has SD 1.00 (0.79 at N = 391). The failures of the test at N = 391-500 (profile
       convex at 0, drift to large kappa) are small-sample effects.
     - *Power (kappa = 0.25).* The LR test rejects in 85 % (17 of 20, MC SE 8 %), the score test in 55 %.
       AUC of LR 0.94 (0.65 at N = 500); LR power at the null arm's empirical 95th percentile 95 %. The gain
       at the true kappa has a median of 5.7 LR units (0.6 at N = 500), more than the 4-fold growth in N,
       because the profile only becomes near-quadratic at this size. Both cohorts at kappa = 0.5 of the
       consistency check (check_large_n) rejected too.
     - *Estimate.* kappa-hat median 0.28 (true 0.25), quartiles 0.21-0.42, never at a bound. The profile
       interval covers the truth in only 80 % (16 of 20; P(<= 16 | 95 %) = 0.016). Two misses lie below
       (kappa-hat 0.07 and 0.01) and two above (0.85 and 1.36), so the interval is too narrow rather than
       shifted. A likely cause is that the profile treats the stage-1 network as known: its error is not
       propagated (theta-hat max error median 0.81; 0.89 at N = 500), and at N = 2,000 it is no longer small
       against the survival information. The largest theta error does not separate the misses (median 0.86
       against 1.16 for the covered), but it is a crude summary. To check: an oracle arm at N = 2,000,
       kappa = 0.25 (paired with power_2000, 20 cohorts, about 1.2 h), then the two-stage bootstrap of the
       review (3.8) if the network is the cause.
     - *beta.* At kappa = 0.25 the kappa = 0 fit underestimates beta_TP53 (bias -0.14: it averages the
       fading hazard ratio), and the free fit does not (+0.04), at about the same RMSE (0.17 and 0.18; all
       events 0.12 and 0.15). Reporting beta from the kappa = 0 fit is right at N = 500, where the free fit
       trades kappa against beta_TP53; at N = 2,000 the free fit is the unbiased choice.
     - Time per cohort 10.7 min at kappa = 0 and 14.2 min at 0.25 (6 workers).
   - *`mhn`'s stage-1 training depends on leftover heap memory (found 9 Dec; retry added).* One power_2000
     replicate (kappa = 0.25, rep 7) stopped with the ZeroDivisionError of the METABRIC calibration, in
     `restricted_gradient_and_score`: a line-search iterate gives a sample probability of exactly 0, and
     `mhn` divides by it. The same fit succeeds in a fresh process (4 of 4, identical result). But fits of
     the same data differ in the 6th digit between processes, and filling freed heap blocks with -1e300
     before a fit made 1 of 3 fail. So `mhn` 1.2.3 reads memory it has not written, or otherwise depends
     on it. The crash is rare in replicates: 1 of 40 fits at N = 2,000 in a long-running worker, none in the
     null, score and power logs of the M1 Pro or the 60 oracle fits. `fit_progression` now retries
     `mhn`'s CV and training up to 3 times on ZeroDivisionError (the CV with the same folds). Rep 7 was
     rerun with it: kappa-hat 0.257, covered, and both starts of the fit at the true kappa agree. With the
     retry, full calibrations succeed 8 of 8 (1 of 5 before). They do not reproduce for METABRIC: in 3 of 7,
     the CV's one-standard-error rule chose lambda 0.0005 instead of 0.002, and log theta then differs by up
     to 5.6. LUAD (lambda 0.01) stays byte-identical. Consequences: keep `truth_metabric_er_pos.json` as it
     is (lambda 0.002, identical to the M1 Pro's) and do not recalibrate it. At G1, drop 0.0005 from the
     METABRIC lambda grid or fix lambda, because the fold fits nearly diverge there. The metabric study's
     replicates use lambda = 1/N = 0.0007, so expect retries there. Worth reporting to the `mhn`
     maintainers.

9. **Review of 9 December 2026 (time-to-event and Markov-chain check).** The review confirmed the chain
   (generator, uniformization, time-inhomogeneity after diagnosis, censored likelihood, nesting with PH
   models) and raised the following; every testable claim was reproduced before acting on it.
   - *3.1, fixed:* `CoxModel.predict_survival` returned the predictions of a **stratified** lifelines model
     grouped by stratum, i.e. attached to the wrong patients (Uno's C 0.430 instead of 0.631 in the review's
     simulation). Columns are now re-aligned by label; `tests/test_baselines.py` checks batch vs row-by-row.
     No result was affected (the WP4 driver does not exist yet).
   - *3.2, fixed:* the partial hazard of a stratified Cox model drops the stratum (2 distinct scores instead
     of 8). `predict_risk(..., tau)` now returns 1 - S(tau | x, z, stratum) for every model; the partial hazard
     is still available as `predict_partial_hazard`, documented as not a risk score.
   - *3.4, option implemented:* TCGA-LUAD has 138 deaths for 33 parameters (about 4 per parameter), and stage
     IV has no death in (0.5, 1] y, so that free baseline level runs to the bound. `Baseline(shape="shared",
     interactions=...)` gives log b[s, m] = eta_s + psi_m plus chosen stratum-by-piece terms; with stage I x
     first year that is 8 baseline parameters instead of 19 (22 in all). Exact gradients and the bridge to a
     Poisson GLM at kappa = 0 are tested (`tests/test_baseline_shape.py`). Proposed for TCGA-LUAD in
     `configs/cohorts.toml`; METABRIC stays stratified. To decide at G1.
   - *Open, before WP4:* proper scoring rules as primary RQ1 metrics (Brier / IBS; Uno's C is not proper for
     t-year risks, Blanche et al. 2019), time-dependent AUC and calibration (slope, ICI) in `metrics.py`;
     censoring weights stratified by collection type (3.5; the Phase-0 checks of finding 7 already cover the
     reverse Cox and the survival comparison).
   - *Open, before the METABRIC fit:* additive background hazard for other-cause deaths under OS (3.6:
     S_OS = S_sMHN exp(-int m), f_OS = (f_sMHN + m S_sMHN) exp(-int m)); 410 of 847 ER+ deaths are of other
     causes.
   - *Open, later:* delayed entry (3.7; needed for MSK / GENIE cohorts), parametric bootstrap of the kappa
     test and a two-stage bootstrap for the kappa interval (3.8, WP3), TRIPOD+AI instead of TRIPOD at G4.

10. **WP3 results of 10 December 2026 and assessment (M3 Pro).** Studies oracle_2000, frailty_2000 and
    power_large of `configs/simulation.toml`, and two scripts, on simulated data only (gate G1/G3):
    `scripts/wp3_prediction.py` (held-out prediction against Cox) and `scripts/wp3_information.py`
    (information about kappa per patient, and the cohort size a test of kappa = 0 needs).
    - *power_large (N = 1,000, 20 cohorts per kappa, 128 min on 6 workers).* The LR test holds its size: 0
      of 20 rejections at kappa = 0, 95th percentile of LR 0.96. It rejects in 45 % at kappa = 0.25 and 40 % at
      0.5 (70 % and 50 % at the null arm's empirical 95th percentile; score test 5 % in both). kappa-hat
      median 0.33 (quartiles 0.13-0.63) and 0.26 (0.10-1.06, at the bound 2 in 15 %); the profile interval
      covers in 95 % and 90 %. The LUAD sample-size curve at kappa = 0.25 is now 13 % at N = 500 (at the
      empirical critical value; the nominal test is invalid there), 45 % (70 %) at 1,000 and 85 % (95 %) at
      2,000.
    - *kappa = 0.5 is no easier to detect than 0.25.* Mean gain at the true kappa is 1.4 against 2.1 LR units
      at N = 1,000 and 1.1 against 0.9 at N = 500. The truth explains why. Without death selection, the TP53
      hazard ratio fades from 1.28 at diagnosis to 1.13 after 1 year and 1.02 after 3 at kappa = 0.25, and
      to 1.06 after 1 year at 0.5. Once the ratios have faded within the first year, faster speeds differ
      only in the first months. So kappa is weakly identified at the top as well as near 0.
    - *oracle_2000 (true network, 20 cohorts paired with power_2000).* Coverage is 18 of 20 (90 %), against
      16 of 20 (80 %) with the estimated network on the same cohorts. LR rejections are 16 against 17, and
      kappa-hat has a median of 0.23 against 0.28. The true network removes 2 of the 4 misses, so stage-1
      error explains part of the undercoverage. But 20 pairs cannot separate 90 % from 95 %
      (P(<= 18 | 95 %) = 0.26). Honest intervals need the two-stage bootstrap (review 3.8); the test does not.
    - *frailty_2000 (N = 2,000, kappa = 0, gamma frailty with variance 0.5, 20 cohorts).* The LR test
      rejects 1 of 20 (5 %), the score test none. kappa-hat is at 0 in 70 % (55 % in power_2000's null
      arm), with a 90th percentile of 0.09. Against the expectation of finding 8, moderate unobserved
      heterogeneity does not fake kappa.
      - A plausible reason, not tested: a frailty fades all hazard ratios, stage and age included, in
        proportion to their size, and the stratified baseline absorbs the average. kappa fades only the
        genotype ratios, and only along the network: a genotype's ratio moves towards those of the states
        it is likely to reach. The two alternatives point in different directions.
      - beta from the kappa = 0 fit is attenuated by 0.01-0.05, as a frailty does.
      - Not tested: a larger frailty variance, or genotype effects that wane by themselves.
    - *Prediction against Cox (`wp3_prediction.py`: 2 cohorts per cell, N = 500 and 2,000, kappa = 0 and
      0.25, test cohorts of 2,000).* The sMHN ties the stratified Cox model.
      - IBS (0.5-3 years) is within 0.0005 (-0.0005 to +0.0002), and Uno's C at 3 years within 0.005.
      - The sMHN lies slightly closer to the true S(t) (RMSE lower by 0.0004-0.004).
      - Both beat Kaplan-Meier by 0.005-0.013 IBS.
      - The true model is better at kappa = 0.25, by 0.003 (N = 2,000) to 0.010 (N = 500) IBS. That is what
        kappa could add. The fitted sMHN does not get it, because kappa-hat stayed small: 0 at N = 500, and
        0.02 and 0.09 at N = 2,000, both genuine optima after refits from several starts. Here the free fit
        therefore predicts like the kappa = 0 fit.
      - With 2 cohorts per cell, this shows parity, not superiority.
    - *Information per patient (`wp3_information.py`, true network; LUAD at kappa 0.05 and 0.1 pooled over 3
      cohorts, otherwise one cohort per point).* It is 2 (l(kappa) - l(0)) / N at the true kappa, and N for
      80 % power is 6.2 / information:

      | Truth | kappa | Cohort N | Information per patient | N for 80 % power |
      | --- | --- | --- | --- | --- |
      | TCGA-LUAD | 0.05 | 3 x 10,000 | 6.2e-4 | 10,000 |
      | TCGA-LUAD | 0.1 | 3 x 10,000 | 1.1e-3 | 5,600 |
      | TCGA-LUAD | 0.25 | 10,000 | 1.6e-3 | 4,000 |
      | TCGA-LUAD | 0.5 | 10,000 | 2.7e-3 | 2,300 |
      | METABRIC ER+ | 0.05 | 5,000 | 3.0e-4 | 21,000 |
      | METABRIC ER+ | 0.1 | 5,000 | 3.5e-3 | 1,800 |
      | METABRIC ER+ | 0.25 | 5,000 | 4.2e-3 | 1,500 |

      - *Noise.* A single cohort's gain has an SD of about 2 sqrt(gain), so each value is uncertain by
        30-100 %. The three LUAD cohorts gave gains of 5.5, 7.4 and 5.8 at kappa = 0.05, and 13.0, 6.0 and
        13.8 at 0.1.
      - *LUAD pooled.* Pooled over the replicate studies at kappa = 0.25 (189 LR units over 85,000 patients),
        LUAD gives 2.2e-3 per patient and an N80 of about 2,800. That agrees with the observed 45 % at 1,000
        and 85 % at 2,000.
      - *METABRIC.* At kappa 0.1-0.25 it carries about 2.7 times LUAD's information per patient, because the
        signal grows with follow-up (to first order, kappa t). Median follow-up in the truths is 9.9 years
        against 1.9. Its value at kappa = 0.05 (gain 1.5) is within the noise of one cohort.
      - *Cost.* METABRIC fits cost about 4.5 times as much per patient: 40 min per fit at N = 5,000, against
        18 min at N = 10,000 in LUAD.
    - *metabric (METABRIC ER+ truth at its real size: N = 1,444, about 840-930 deaths, follow-up up to 25
      years; kappa 0 and 0.1, 20 cohorts each; 35-45 min per replicate alone, 44 and 106 min on 6 workers,
      9 h in all).*
      - *Null.* The LR test rejects 0 of 20, the score test 0. kappa-hat is at 0 in 50 % (theory 50 %), and the
        95th percentile of LR is 1.8. Unlike LUAD (valid from about 1,000), the test holds its size at the
        real METABRIC size.
      - *Power at kappa = 0.1.* The LR test rejects in 10 of 20 (50 %, MC SE 11 %; 55 % at the empirical
        critical value; AUC 0.84). The score test rejects in none (AUC 0.76). The information run predicted
        about 70 %. Its single METABRIC cohort was optimistic: the mean gain at the true kappa here is 1.2 LR
        units, 8.6e-4 per patient, against 3.5e-3.
      - *kappa-hat splits in two.* 10 cohorts give 0.07-0.39, and 9 of them reject kappa = 0. The other 10
        give 0-0.035, and in 5 of those the data reject the true kappa = 0.1 (LR at the truth 5.3-10.3), so
        coverage is 15 of 20 (75 %; P(<= 15 | 95 %) = 0.003). All misses lie below the truth. Both starts of
        the fit at the truth agree to 0.01 in every cohort, so these are not optimizer misses. The mean of
        kappa-hat is 0.099 (median 0.077), never at the bound 2.
      - *Likely cause: stage 1.* The METABRIC network is estimated far worse than LUAD's: the largest |error|
        of log Theta has a median of 2.9-3.2, against 0.7-0.8 in power_large and power_2000 (lambda = 1/N =
        0.0007, below the CV choice 0.002, near where `mhn`'s fold fits nearly diverge; finding 8). The
        misses have larger errors (median 3.1 against 2.8), but not significantly so with this crude
        summary (Mann-Whitney p = 0.2). A wrong network sets a wrong direction for the fading, and the data
        then reject kappa > 0 along it. Being checked: metabric_oracle (true network, the same 20 kappa = 0.1
        cohorts, paired).
      - *beta.* At kappa = 0.1 the free fit's beta has twice the RMSE of the kappa = 0 fit (0.25 against
        0.12; biases of both at most 0.19, FGFR1_amp). Report beta from the kappa = 0 fit in METABRIC too.
    - *What kappa means.* Its unit is MHN time units per year since diagnosis. MHN time is fixed by the
      oMHN, whose observation (diagnosis) event has base rate 1. One MHN time unit is therefore about the
      length of a tumour's history before diagnosis (modulated by the observation effects), and 1 / kappa is
      the number of years after diagnosis that the same amount of progression takes. In patient terms, the
      new events (of the 10) in the first year after diagnosis, cohort average, are:

      | kappa | TCGA-LUAD | METABRIC ER+ |
      | --- | --- | --- |
      | 0.05 | 0.21 | 0.23 |
      | 0.1 | 0.42 | 0.44 |
      | 0.25 | 0.98 | 1.02 |
      | 0.5 | 1.77 | 1.81 |

      - Tumours that took 10-20 years from the first driver to diagnosis give kappa = 0.05-0.1. About one new
        driver of these 10 genes per patient-year (kappa = 0.25) is high.
      - kappa is an effective speed under treatment, so it need not equal the speed before diagnosis.
      - With time in months, kappa would be per month (1/12 of the value per year).
    - *Assessment.*
      - *Correctness.* The model is a correct extension of the MHN to time-to-event data:
        - death is an absorbing state with a genotype-dependent hazard;
        - the MHN generator drives the genotype after diagnosis;
        - likelihood and gradients are exact;
        - it equals Schill's expanded form (A5) and nests the PH model at kappa = 0 (A2, B1, B2).
      - *Identification.* The survival data reach the network only through kappa, and kappa only through
        genotype hazard ratios that fade along the network. The free baseline absorbs every common time
        trend, and the signal is small:
        - At TCGA-LUAD's size (391 patients, 138 deaths), no test has useful power and the LR test is invalid.
          There the sMHN is in effect a PH model with genotype covariates, and kappa is a sensitivity parameter.
        - From about 1,000 patients, the LR test holds its size and beta from the free fit is unbiased.
        - From 2,000, kappa = 0.25 is detected in 85 %.
        - Plausible kappa (0.05-0.1) needs about 5,600-10,000 LUAD patients. METABRIC, at its real size
          (1,444) and with its long follow-up, already holds the size and detects kappa = 0.1 in 50 % with
          the estimated network; half its cohorts put kappa-hat near 0 (stage 1 suspected).
      - *Against Cox.* The sMHN loses nothing in prediction: in simulation, IBS and C are equal and it lies
        slightly closer to the true curves. It is directly comparable: same predictors, same
        S(t | x, z, stratum), same metrics. It can gain only where kappa is identified. Two things Cox cannot
        do at all: predict how a surviving patient's tumour genotype evolves (P(x(t) | alive at t)), and
        give genotype hazard ratios that change with time along the network.
      - *Stage 1.* The network comes from the cross-sectional genotypes. The survival data barely inform it
        (oracle studies), so the joint estimator would add little.
    - *Consequences (proposed for G1).*
      1. TCGA-LUAD: report the kappa = 0 fit, with kappa as a sensitivity analysis at fixed values (0.05,
         0.1, 0.25), not as a tested parameter.
      2. METABRIC ER+ (1,444 patients, up to 25 years of follow-up) is the one cohort at hand where plausible
         kappa is detectable: in the metabric study the test holds its size and finds kappa = 0.1 in 50 %.
         Before the real fit: fix the stage-1 network's quality (metabric_oracle says how much it costs; a
         larger stage-1 lambda, or the network from a larger genotype-only breast cohort such as AACR GENIE),
         and the background hazard (finding 9, 3.6) or the disease-specific endpoint.
      3. Larger cohorts: MSK-CHORD (`msk_chord_2024` on the cBioPortal datahub; about 25,000 patients of five
         cancer types, panel genotypes, overall survival) would give the size. Its patients are sequenced
         after diagnosis, so it needs delayed entry (review 3.7).
      4. Genotypes after diagnosis (paired primary and relapse or metastasis samples, ctDNA) inform kappa
         directly, and are the stronger route; the likelihood takes them as one more transition factor.
      5. Interval for kappa: the two-stage bootstrap (stage-1 error, oracle_2000).
      6. constant_baseline stays low priority; frailty at N = 391 is superseded by frailty_2000.

## Next steps (proposed order)

1. G1 with the supervisor: endpoint, horizons, candidate genes and events, strata (NPI vs stage in METABRIC),
   stage-1 penalty (finding 2), baseline cuts; then fill in `docs/analysis_plan.md`.
2. ~~Download the TCGA-LUAD tarball (mutations) and rerun `scripts/phase0_cohorts.py`.~~ Done 9 Dec (finding 4).
3. ~~Port Phase-0 checks B1-B4 into `scripts/`.~~ Done 9 Dec (finding 7).
4. WP3 simulation study: driver, pilot and consistency check done 9 Dec (finding 8); run the studies of
   `configs/simulation.toml` (bias of beta, coverage of the kappa interval, power curve 500-2,000 patients,
   behaviour at kappa = 0, both estimators) and write up for gate G3. Design sized for the M1 Pro (about
   2-3 h per study since the redesign of 9 Dec, finding 8). Done: null (type-I error of the LR test 14.5 %
   at N = 391); coverage stopped after 41 replicates; score (score test 1.5 % on the same cohorts); power
   at N = 500 (no useful power for either test at kappa <= 0.5); oracle (the true network does not recover
   power: the limit is the survival information, not stage 1); power_2000 (at N = 2,000 the LR test holds
   its size and detects kappa = 0.25 in 85 %, but the interval covers in only 80 %). Done 10 Dec (finding
   10): oracle_2000 (90 % coverage with the true network: stage-1 error is part of the undercoverage),
   frailty_2000 (a frailty does not fake kappa), power_large (N = 1,000: size holds, 45 % power at 0.25),
   prediction (ties Cox), information (N for 80 % power) and metabric (N = 1,444: size holds, 50 % power at
   kappa = 0.1, coverage 75 %). Running: metabric_oracle (is METABRIC's undercoverage stage-1 error?).
   constant_baseline low priority.
5. Improving the kappa test and estimate (finding 8), in this order:
   - keep the LR test and calibrate it by a parametric bootstrap from the kappa = 0 fit for each real
     cohort (B = 200 kappa = 0 and free fits, about 3 h at N = 500 on 6 workers). The score test holds its
     size (1.5 % at N = 391) but has no power (power study), so it is not the fix. Calibration repairs
     only the size: at N = 500 even a calibrated test has about 13-23 % power at kappa = 0.25-0.5, so
     kappa is a sensitivity parameter there, not a hypothesis the cohort can test;
   - report beta from the kappa = 0 fit unless kappa is supported, since the free fit trades beta_TP53
     against kappa;
   - bound kappa by what is biologically plausible, or give it a weakly informative prior, and report it
     in interpretable units (new events per patient-year at diagnosis). kappa = 2 means about 9 new events
     per patient-year in LUAD;
   - be aware that survival with genotypes at diagnosis identifies kappa only through fading hazard
     ratios, which unobserved heterogeneity (frailty study) and waning effects also produce. Separating
     them needs information on progression after diagnosis: a second genotype (relapse or metastasis
     samples, ctDNA), which the likelihood can take as one more transition-probability factor, or an
     external time scale for the network. Larger cohorts help only as far as the power studies show.
6. WP4: metrics of finding 9 (Brier / IBS primary, time-dependent AUC, calibration, censoring weights by
   collection type), then the CV driver over the model ladder with paired bootstrap CIs.
7. Before the METABRIC fit: background hazard for other-cause deaths (finding 9, 3.6).
