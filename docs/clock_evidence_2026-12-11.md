# The missing clock: evidence, Schill's model and the build

*11 December 2026. Builds on the project notes (claude.ai project "Hazard": `claude/sMHN_soundness_theorems.md` with T1–T12, `claude/sMHN_notes_part5.md` §29, `claude/sMHN_review_2026-12-10.md`). Every number in sections 1–2 is reproduced by `python scripts/clock_information.py` (outputs in `results/clock/`). New numbers use the calibrated TCGA-LUAD truth of the repository (`results/wp3/truth_tcga_luad.json`, `main` 4c4d374: 10 events, SYM_SPARSE oMHN, β, shared baseline with 4 stage strata, real censoring), computed with independent code (dense matrix exponentials and sparse uniformization), not with the `smhn` engine.*

## Bottom line

1. **The missing piece is data, not model structure.** κ, and the holding-time directions δ of T8, can only be learned from an observation of the tumour's state at a known time after a known starting state. A cross-section never gives that, because its time origin (tumour initiation) is unknown. Death gives a known time but hides the state.
2. **A dated second genotype is the decisive observation.** In the LUAD truth at κ = 0.1/yr, one genotype taken 1 year after diagnosis carries 41.7 units of Fisher information about κ. One survival patient carries 0.063–0.097 once the baseline (and β) are estimated. One pair is worth roughly 400–650 survival patients; about 15–20 such pairs give the power that survival alone reaches with 6,000–10,000 patients (the repository's simulation study: 5,600).
3. **Such data exist.** 152 dated primary–metastasis pairs in the public MSK LUAD organotropism cohort (median 11.9 months apart, project check of 8 Dec), 143 GENIE BPC NSCLC patients with several NGS tests, 48 TRACERx patients with recurrence biopsies, 256 GLASS glioma patients with DNA at two or more time points.
4. **Schill did not freeze the genotype after diagnosis.** Freezing is his device for learning the cross-section (thesis §6.1; oMHN footnote 4). His survival likelihood (§6.2), his outlook (ch. 7) and his 2025 slides let events accumulate after diagnosis, and slide 9 lets treatment change every event's rate. κ = 0 is his model with the clock switched off.
5. **The model stays one valid Markov chain** if death, competing death, relapse and treatment regimes are states, rows or regime switches, and censoring, delayed entry and sampling are the observation scheme, not events. The likelihood is then the panel-data multistate likelihood (a forward algorithm through matrix exponentials). Schill's eqs. 6.5–6.9 are its special case without intermediate observations.

## 1. Identifiability of the clock

### 1.1 Cross-sections and the jump chain

**Proposition A (time-change invariance).** Let a chain leave state x to x + e_i at rate λ_i(x) and be observed (diagnosed) at rate u(x). Multiply every exit rate of each state x by an arbitrary s(x) > 0. Then the distribution of the state at the observation event is unchanged.

*Proof.* With S = diag(s): U_s − Q_s = (U − Q)S and U_s = US, so p_s = US·S⁻¹(U − Q)⁻¹e_∅ = p. ∎

An observation that the tumour triggers itself, at an unknown time since an unknown origin, reveals only which transition comes next in each state (the embedded jump chain), never how long the tumour stays there. Checked numerically on a random 4-event oMHN with a speed s(x) that is not log-linear: the largest change in p is 5.6 × 10⁻¹⁷.

- Within log-linear MHNs the representable speeds are s(x) = κ·exp(δᵀx): the calendar scale κ plus the n directions δ of T8, so n + 1 parameters that the cross-section cannot see and that S(t | x) needs whenever κ > 0.
- For a cMHN (u ≡ 1) only a constant s is representable. Choosing a cMHN is therefore itself an assumption about holding times (δ = −ω in T8).

### 1.2 Known origin, known time

**Proposition B.** If the starting state x₀ is known and the state is observed at a known time t > 0, its law e^{t·QS}e_{x₀} depends on s (to first order e_{x₀} + t·s(x₀)·Qe_{x₀}). The same holds when the observation is triggered by the tumour but its time T since the known origin is recorded: the joint law of (state, T) depends on s, only its marginal over T does not.

In the 4-event example a genotype observed one time unit after a known start differs by up to 0.35 between the two chains. So the obstacle before diagnosis is the unknown origin, not that tumours cause their own diagnosis. After diagnosis the origin is known, and any dated look at the state identifies the clock.

### 1.3 Death as a weak clock

Death comes at a known time from a known state but does not show the state. By T7, to first order in κ (constant baseline, rate scale 1),

  h(t | x) = μ(x) + κ Σ_{i∉x} λ_i(x)·(1 − e^{−Δ_i t}),  Δ_i = μ(x + e_i) − μ(x).

κ enters only as a genotype-specific drift of the hazard. It vanishes when β = 0, and it saturates once the harmful events had time to occur. A flexible baseline absorbs any drift shared by all patients, so the information lies in the differences of drift between genotypes: a structured non-proportional-hazards term. Frailty selection, waning treatment effects and other-cause deaths produce similar patterns (review of 10 Dec: unmodelled other-cause deaths mimic about 70 % of a true κ = 0.1). Abstractly, the time to death is phase-type, and phase-type representations are not unique, so death times alone cannot determine the generator. The MHN's log-linear structure narrows the set but leaves the likelihood nearly flat in κ (T11, T12).

### 1.4 The evidence ladder

| Evidence | What it reveals | Identifies | Where |
| --- | --- | --- | --- |
| a. genotype twice, same lineage, known interval | new events in known time | κ_post, event-specific speeds, δ | repeat biopsies, GLASS, GENIE BPC multi-NGS |
| b. genotype once at a known time after diagnosis, sampling not driven by the state | how the genotype distribution drifts with time | κ_post, about 4 times less per patient than (a) | sequencing dates in GENIE/MSK, if the trigger is modelled |
| c. dated event that is also a network row | one transition in both clocks | that row's speed; links κ_pre and κ_post | relapse/metastasis via metMHN's seeding row (xMHN-met) |
| d. clock events with known calendar rate | elapsed time before diagnosis | δ, and κ_pre if the rate is known in years | clock-like mutation counts, molecular timing (WGS) |
| e. age at diagnosis | time since birth, not since initiation | κ_pre, under strong assumptions | project test D4 |
| f. death time | integral of μ along the hidden path | κ_post only through β contrasts | what TCGA-LUAD has |

Check for (d): two networks with the same cross-section (a T8 gauge pair) give different cross-sections (largest difference 0.030) once one extra event with a fixed, state-independent rate is added. Independent events therefore pin δ, as the "background clock" items of Gotovos et al. do for the observation time.

## 2. Information by data type

Expected Fisher information about κ per patient (per year⁻²), LUAD truth:

| Data per patient | κ = 0 | κ = 0.1 | κ = 0.25 |
| --- | --- | --- | --- |
| Survival only, raw I_κκ (no nuisance) | 2.77 | 0.82 | 0.34* |
| Survival only, efficient: baseline level, time shape and strata estimated | 0.88 | 0.097 | |
| Survival only, efficient: baseline and β estimated | 0.59 | 0.063 | |
| Second genotype 0.5 y after diagnosis, exact | | 21.4 | 8.2 |
| Second genotype 1 y after diagnosis, exact | | 41.7 | 15.5 |
| … with 15 % false negatives and 0.5 % false positives per event | | 31.3 | 12.0 |
| Second genotype 2 y after diagnosis, exact | | 79.4 | 27.5 |
| One genotype at a known time 1 y after diagnosis, none at diagnosis | | 10.6 | 7.2 |

*Survival rows use the 120 most likely genotypes at diagnosis (90 % of the mass); the starred value uses the 361 most likely (98.8 %). Censoring follows the reverse Kaplan–Meier curve of the 391 real patients; covariates enter through stage stratum and two covariate groups per stratum.

Rules of thumb and checks:

- **Pairs:** I ≈ s·E[Λ(x₀)]/κ = (expected new events per pair)/κ². Here E[Λ(x₀)] = 4.38 in MHN units, so 0.44 new events per pair-year at κ = 0.1, and SE(κ)/κ ≈ 1/√(new events observed). For same-lineage pairs a first estimate needs no model fit: κ̂ ≈ (new events seen) / Σ_k s_k·Λ(x₀k).
- **Power:** 80 % at κ = 0.1 (one-sided 5 %) needs total information ≈ 6.2/κ² = 618: about 15 exact or 20 noisy one-year pairs, against 6,400 (baseline estimated) to 9,900 (baseline and β estimated) survival patients. The repository's simulation study put the survival figure at 5,600.
- **Opposite behaviour in κ:** survival information collapses as κ grows (0.59 → 0.063 between κ = 0 and 0.1, because genotype hazard ratios fade within the first year), whereas pair information per unit κ² stays constant.
- **150 one-year pairs:** SE(κ) = 0.013/yr with δ fixed and 0.023/yr with the 10 gauge parameters δ estimated as well (the information matrix for (κ, δ) has full rank); SE(δ_j) = 0.27–0.47. The oMHN gauge (δ = 0) and the cMHN gauge (δ = −ω) differ by 0.85–1.45 for TP53, KRAS, NF1 and EGFR, so pairs settle T8's open choice.
- **Schill's treatment edges:** with 150 pairs the ten event-specific speeds have SE 0.028–0.052/yr each (0.031–0.063 with misclassification) at κ_i = 0.1, against 1.1–17/yr from survival alone (project notes §26).
- **Death selection** hardly matters: 41.5 against 41.7 per pair among 1-year survivors in stage I.
- **Numerical checks:** the probabilities of all observable outcomes sum to 0.994–0.998 per genotype; raw I_κκ is 0.79 with the 361 most likely start genotypes (98.8 % of the mass) and 0.82 with the 120 used for the efficient values (90 %); the pair value from the Fréchet-derivative route equals the direct one (41.69).

*Limits.* These numbers are idealized: same lineage, exact interval, sampling independent of the state, network known. Real pairs are mostly primary against metastasis (metMHN structure; seeding time hidden and often before diagnosis), misclassified, and selected (biopsies at relapse). Their information will be lower, but there is a factor of several hundred to spend.

## 3. Schill's frozen or unfrozen genotype

- **Diagnosis event (thesis §6.1):** outgoing effects of diagnosis are fixed at 0, "thereby 'freezing' the tumor progression". The oMHN paper says this construction is only needed for learning, and its footnote 4 proposes to unfreeze it for extrapolation, ideally with treatment effects (read in the bioRxiv version in the project).
- **Death event (thesis §6.2, Fig. 6.2):** survival data "do not show any other events that might have accumulated after diagnosis"; eqs. 6.5–6.9 propagate the full Q from the genotype at diagnosis.
- **Outlook (ch. 7):** state-space restriction stops helping for survival because one is "looking into the future and all states may be reachable".
- **Time unit (p. 61):** primary-tumour models measure time relative to mean tumour age, survival data in days; include a diagnosis event and "learn its base rate in terms of absolute time units". That base rate is κ_pre.
- **Slides of 28 May 2025:** slides 7–9 draw the genotype at death with unknown entries; slide 8 separates biopsy from treatment start; slide 9 adds a treatment node with edges to every event and to death.

Consequence: in Schill's full proposal the clock has n + 1 parameters (κ_pre and n treatment effects Θ_{i,T}, so κ_post,i = κ_pre·Θ_{i,T}), plus the n directions δ. His recipe learns them from survival, the one channel that carries almost none of this information (section 2). Repeat genotypes carry it.

## 4. Data or model?

Data: no change of model can create information that the observations do not contain, and genotype-at-diagnosis plus death contains almost none about the clock. Two model parts are needed to use the right data:

1. an **observation layer**, so that any observation of the state at a known time (a genotype sample, a relapse scan, a death, a censoring, a late entry) enters the same chain likelihood;
2. **treatment regimes**, so that κ_post is estimated where treatment acts and is not forced to equal κ_pre.

## 5. One valid Markov chain

### 5.1 States, rows and regimes

- **Before diagnosis:** the oMHN or metMHN chain (θ, ω), time-homogeneous (required, because tumour age is unknown). Diagnosis is a stopping time: by the strong Markov property the likelihood factorizes into p(x_D | θ, ω) times the post-diagnosis part (T9).
- **After diagnosis:** state = (genotype of the primary or residual disease; for xMHN-met, seeded flag and metastasis genotype; relapse observed or not; alive / dead of cancer / dead of other causes). Rows:
  - genomic events at κ_post·λ_i(x)·e^{τ_i(regime)} (Schill's treatment edges; one common κ first);
  - relapse or metastasis detection as a log-linear row;
  - cancer death μ(x, relapse) = exp(α + βᵀx + …);
  - other-cause death m(age₀ + t), a known function of attained age. It factorizes exactly (T5) and keeps the chain Markov on (state, age).
- **Regimes** (surgery, adjuvant therapy, a new line) switch at recorded times. A piecewise-homogeneous chain is Markov, and its transition matrices are ordered products of exponentials (T1).

### 5.2 Observation scheme, not states

- **Censoring** is part of the observation scheme. Under independent censoring a censored patient contributes S(C) and the chain is unchanged (T4). Adding censoring as an MHN event is either harmless (a state-independent rate factors out) or a model of dependent censoring that the data cannot check ([Tsiatis 1975](https://doi.org/10.1073/pnas.72.1.20) (not read in full)). So do not add it; model collection type in the censoring weights instead (Phase-0 finding).
- **Delayed entry** (sequencing after diagnosis, GENIE/MSK): condition on survival to entry; a genotype measured at entry restarts the chain there (T4).
- **Sampling times** of later genotypes: if they are fixed by protocol, ignorable; if relapse triggers them, the relapse row must be in the chain, and the sample is an observation at that known time (Proposition B still identifies the clock).

### 5.3 Likelihood

For patient k with observation times t_1 < … < t_J:

  L_k = p(x_D) · w_endᵀ P(t_{J−1}, t_J) O_{J−1} ⋯ O_1 P(0, t_1) v_0,

- v_0 is e_{x_D}, or a distribution over the hidden part (for example P(seeded | x_D) from metMHN);
- P(s, t) is the ordered product of matrix exponentials of the generator over regimes and baseline pieces;
- O_j is diagonal and holds the emission probability of observation j: a genotype through a per-event misclassification matrix and the sampled lineage, or "no relapse seen at this scan";
- w_end is the vector of cancer-death plus other-cause death rates for a death, 1 for a censoring.

Without intermediate observations this is exactly Schill's f = dᵀQe^{tQ}p(0) and 1 − F. It is the panel-data Markov likelihood of multistate modelling, and the current uniformization engine needs only an emission step at each observation time.

### 5.4 Estimation and validation

1. Stage 1: the network from large cross-sections (oMHN or metMHN), δ fixed by the penalty for now.
2. Timed cohort (pairs, relapse, death): estimate κ_post, then δ and the event-specific τ_i where the pairs allow, jointly with the relapse and death rows.
3. Cohorts without timed genotypes (TCGA-LUAD OS): keep κ = 0 as the primary model; for network dynamics use κ_post from step 2 as a fixed input with its uncertainty propagated, valid only for comparable treatment.
4. Validation that Cox cannot offer: predict held-out second genotypes from the first (log score), and survival calibration as now.

## 6. Related research

**The Cox model and its MHN rows.** Every MHN row is a proportional-hazards model with a constant baseline (Schill's thesis, §2.1), which is why κ = 0 nests the exponential and piecewise-exponential Cox-type models ([Cox 1972](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x) (not read in full)). In counting-process language ([Andersen 1982](https://doi.org/10.1214/aos/1176345976) (not read in full)), the sMHN death hazard is a Cox model whose time-dependent covariate, the genotype, is internal and measured once; the matrix exponential integrates over its unseen path. κ then shows up as a time-by-genotype departure from proportional hazards of the kind that weighted-residual tests target ([Grambsch 1994](https://doi.org/10.1093/biomet/81.3.515) (not read in full)), a signal those tests detect only with many events.

**Multistate and joint models need repeated looks.** Panel-data Markov models estimate transition intensities from states seen at several known times ([Kalbfleisch 1985](https://doi.org/10.1080/01621459.1985.10478195) (not read in full)), and Kay applied a Markov model to cancer markers and disease states in survival studies ([Kay 1986](https://doi.org/10.2307/2530699) (not read in full)). The msm package fits such panel data, including hidden Markov models for misclassified states ([Jackson 2011](https://doi.org/10.18637/jss.v038.i08) (not read in full)). Joint models link a repeatedly measured marker to event times through a latent process ([Henderson 2000](https://doi.org/10.1093/biostatistics/1.4.465) (not read in full)). Whether the observation scheme may be ignored is itself a condition to check ([Gruger 1991](https://doi.org/10.2307/2532149) (not read in full)), and dependent censoring cannot be identified from the observed times alone ([Tsiatis 1975](https://doi.org/10.1073/pnas.72.1.20) (not read in full)). Times to absorption in a hidden chain are phase-type, whose representations are not unique ([O'Cinneide 1989](https://doi.org/10.1080/15326348908807108) (not read in full); [Aalen 2014](https://doi.org/10.1002/9781118445112.stat06048) (not read in full)). The method of stages ([Cox 1955](https://doi.org/10.1017/s0305004100030231) (not read in full)) is the classical licence for adding hidden phases, such as M3's growth phase, while keeping the chain Markov.

**Progression models get time only from timed data.** Learning a hypercube CTMC from cross-sections is underspecified, and extra independent items act as a background clock whose posterior on the observation time sharpens as items are added ([Gotovos 2021](https://doi.org/10.48550/arXiv.2107.02911)). HyperTraPS-CT writes each datum as an ancestor state, a descendant state and a time window, so longitudinal pairs and timed samples enter one likelihood; its cancer example (AML) had no timing information ([Aga 2024](https://doi.org/10.1371/journal.pcbi.1012393)). Neurology met the same wall: the cross-sectional event-based model gives only an ordering, and the temporal event-based model gets timescales in years from repeat visits, with single visits informing stage but not transition times ([Wijeratne 2023](https://doi.org/10.1162/imag_a_00010)). The MHN community has no calendar clock yet: the newest Bayesian MHN predicts "short-term risk" over one unit of Markov time and links it to survival only through Kaplan–Meier curves ([Hu 2026](https://doi.org/10.1093/bioinformatics/btag526)), and no published MHN with a death event turned up in PubMed. metMHN adds seeding and paired metastases in relative time ([Rupp 2024](https://doi.org/10.1093/bioinformatics/btae250) (not read in full)); TreeMHN learns from tumour phylogenies, which give order, not years ([Luo 2023](https://doi.org/10.1038/s41467-023-39400-w) (not read in full)).

**Calendar clocks before diagnosis exist but are external.** Molecular timing with CpG>TpG mutations, assuming a roughly fivefold rise of the mutation rate in the 15 years before diagnosis, places whole-genome duplications years and sometimes a decade or more before diagnosis ([Gerstung 2020](https://doi.org/10.1038/s41586-019-1907-7)). Clock-like signatures accumulate in proportion to age at tissue-specific rates ([Alexandrov 2015](https://doi.org/10.1038/ng.3441) (not read in full)). Incidence curves combined with mutation rates calibrate multistage models in years ([Tomasetti 2014](https://doi.org/10.1073/pnas.1421839112) (not read in full); [Meza 2008](https://doi.org/10.1073/pnas.0801151105) (not read in full)). Screening studies estimate the sojourn time of a latent preclinical phase because screens look at the state at times the disease did not choose ([Duffy 1995](https://doi.org/10.1002/sim.4780141404) (not read in full)), the same logic as Proposition B. These bridge κ_pre, which survival prediction needs only indirectly.

**Clinical multistate models already run in months.** Multistage models with genomic covariates on each transition predict remission, relapse and death in AML ([Gerstung 2017](https://doi.org/10.1038/ng.3756) (not read in full)), and a multistate model of locoregional and distant relapse with competing deaths describes breast cancer over two decades ([Rueda 2019](https://doi.org/10.1038/s41586-019-1007-8) (not read in full)). This is the xMHN's clinical layer; its months come from dated clinical transitions.

## 7. Cohorts with timed genotypes

| Cohort | Timed repeat information | Caveats |
| --- | --- | --- |
| MSK LUAD organotropism ([Lengel 2023](https://doi.org/10.1016/j.ccell.2023.03.018) (not read in full)), public | 152 patients with matched primary and metastasis, median 11.9 months apart, MSK-IMPACT as metMHN (project check, 8 Dec) | primary vs metastasis lineage; outcome-dependent selection; overlaps metMHN's training data |
| GENIE BPC NSCLC ([Choudhury 2023](https://doi.org/10.1158/1078-0432.CCR-23-0580)) | 2,004 samples from 1,846 patients, 143 with several NGS tests; dated regimens, imaging progression; analyses left-truncated at the report date | panels differ by centre; mostly advanced disease |
| TRACERx ([Al Bakir 2023](https://doi.org/10.1038/s41586-023-05729-x)) | 126 of 421 with paired primary and metastatic samples; 142 recurrences, 67 recurrence samples from 48 patients; median time to recurrence 353.5 days; metastasis-unique drivers in 33 % | controlled access; multi-region WES; early divergence in 25 % |
| TRACERx ctDNA ([Abbosh 2023](https://doi.org/10.1038/s41586-023-05776-4) (not read in full)) | 1,069 plasma samples from 197 patients tracking mutations found in the resected tumour | tumour-informed assays follow known clones and cannot count new events |
| GLASS ([Varn 2022](https://doi.org/10.1016/j.cell.2022.04.038)) | 256 of 304 glioma patients with DNA at two or more time points, surgical interval recorded | glioma; temozolomide hypermutation |
| MSK-CHORD ([Jee 2024](https://doi.org/10.1038/s41586-024-08167-5)) | 24,950 patients, survival left-truncated at sequencing | number of patients with repeat samples not stated in what was read |

## 8. Plan

1. **Engine:** generalise `SurvivalData` to a list of dated observations per patient (genotype with misclassification and lineage, relapse scan, death, censoring, entry) and add the emission step O_j to the uniformization loop. Acceptance: equal to the current engine without intermediate observations; equal to dense `expm` with them.
2. **Simulation first (WP3 style):** simulate pairs plus survival from the LUAD truth at the sample sizes of the real cohorts; check bias and coverage of κ (and of δ, τ_i) with and without misclassification and with relapse-triggered sampling.
3. **First real estimate:** the 152 MSK primary–metastasis pairs within xMHN-met (metMHN chain continued after diagnosis), with the 24-month selection rule handled by conditioning. Report κ̂ as new events per patient-year with its interval, and the raw count estimator as a check.
4. **Apply** for GENIE BPC NSCLC (same-lineage repeat tests, treatment lines) and TRACERx (recurrence biopsies), as already proposed on 8 Dec.
5. **TCGA-LUAD:** κ = 0 primary OS model; κ from step 3 as a sensitivity input with its uncertainty; stop testing κ = 0 there.
6. **Report the clock** as "speed after diagnosis under the cohort's treatment", never transported across treatment regimes without saying so.

## References

Project sources: Schill R., *Mutual Hazard Networks: Markov chain models of cancer progression*, dissertation, Regensburg 2022 (§2.1, §6.1–6.2, ch. 7); Schill R., slides "Death, drug resistance, derivative of exp(tQ)", 28 May 2025; oMHN bioRxiv preprint 2023.12.03.569824 in the project (published as [Schill 2024](https://doi.org/10.1089/cmb.2024.0666)); repository `SimonKerner/mhn-interdisciplinary-project`, `main` 4c4d374.

- [Aalen 2014](https://doi.org/10.1002/9781118445112.stat06048) (not read in full). Phase-type distributions in survival analysis. Wiley StatsRef.
- [Abbosh 2023](https://doi.org/10.1038/s41586-023-05776-4) (not read in full). Tracking early lung cancer metastatic dissemination in TRACERx using ctDNA. Nature.
- [Aga 2024](https://doi.org/10.1371/journal.pcbi.1012393). HyperTraPS-CT: inference and prediction for accumulation pathways with flexible data and model structures. PLOS Comput Biol.
- [Al Bakir 2023](https://doi.org/10.1038/s41586-023-05729-x). The evolution of non-small cell lung cancer metastases in TRACERx. Nature.
- [Alexandrov 2015](https://doi.org/10.1038/ng.3441) (not read in full). Clock-like mutational processes in human somatic cells. Nat Genet.
- [Andersen 1982](https://doi.org/10.1214/aos/1176345976) (not read in full). Cox's regression model for counting processes: a large sample study. Ann Stat.
- [Choudhury 2023](https://doi.org/10.1158/1078-0432.CCR-23-0580). The GENIE BPC NSCLC cohort. Clin Cancer Res.
- [Cox 1955](https://doi.org/10.1017/s0305004100030231) (not read in full). A use of complex probabilities in the theory of stochastic processes. Proc Camb Phil Soc.
- [Cox 1972](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x) (not read in full). Regression models and life-tables. J R Stat Soc B.
- [Duffy 1995](https://doi.org/10.1002/sim.4780141404) (not read in full). Estimation of mean sojourn time in breast cancer screening using a Markov chain model. Stat Med.
- [Gerstung 2017](https://doi.org/10.1038/ng.3756) (not read in full). Precision oncology for acute myeloid leukemia using a knowledge bank approach. Nat Genet.
- [Gerstung 2020](https://doi.org/10.1038/s41586-019-1907-7). The evolutionary history of 2,658 cancers. Nature (its correction concerns the author list).
- [Gotovos 2021](https://doi.org/10.48550/arXiv.2107.02911). Scaling up continuous-time Markov chains helps resolve underspecification. NeurIPS 2021.
- [Grambsch 1994](https://doi.org/10.1093/biomet/81.3.515) (not read in full). Proportional hazards tests and diagnostics based on weighted residuals. Biometrika.
- [Gruger 1991](https://doi.org/10.2307/2532149) (not read in full). The validity of inferences based on incomplete observations in disease state models. Biometrics.
- [Henderson 2000](https://doi.org/10.1093/biostatistics/1.4.465) (not read in full). Joint modelling of longitudinal measurements and event time data. Biostatistics.
- [Hu 2026](https://doi.org/10.1093/bioinformatics/btag526). Quantifying uncertainty of predictions from cancer progression models. Bioinformatics.
- [Jackson 2011](https://doi.org/10.18637/jss.v038.i08) (not read in full). Multi-state models for panel data: the msm package for R. J Stat Softw.
- [Jee 2024](https://doi.org/10.1038/s41586-024-08167-5). Automated real-world data integration improves cancer outcome prediction (MSK-CHORD). Nature.
- [Kalbfleisch 1985](https://doi.org/10.1080/01621459.1985.10478195) (not read in full). The analysis of panel data under a Markov assumption. JASA.
- [Kay 1986](https://doi.org/10.2307/2530699) (not read in full). A Markov model for analysing cancer markers and disease states in survival studies. Biometrics.
- [Lengel 2023](https://doi.org/10.1016/j.ccell.2023.03.018) (not read in full). Genomic mapping of metastatic organotropism in lung adenocarcinoma. Cancer Cell.
- [Luo 2023](https://doi.org/10.1038/s41467-023-39400-w) (not read in full). Joint inference of exclusivity patterns and recurrent trajectories from tumor mutation trees. Nat Commun.
- [Meza 2008](https://doi.org/10.1073/pnas.0801151105) (not read in full). Age-specific incidence of cancer: phases, transitions, and biological implications. PNAS.
- [O'Cinneide 1989](https://doi.org/10.1080/15326348908807108) (not read in full). On non-uniqueness of representations of phase-type distributions. Stochastic Models.
- [Rueda 2019](https://doi.org/10.1038/s41586-019-1007-8) (not read in full). Dynamics of breast-cancer relapse reveal late-recurring ER-positive genomic subgroups. Nature.
- [Rupp 2024](https://doi.org/10.1093/bioinformatics/btae250) (not read in full). Modeling metastatic progression from cross-sectional cancer genomics data. Bioinformatics.
- [Tomasetti 2014](https://doi.org/10.1073/pnas.1421839112) (not read in full). Only three driver gene mutations are required for the development of lung and colorectal cancers. PNAS.
- [Tsiatis 1975](https://doi.org/10.1073/pnas.72.1.20) (not read in full). A nonidentifiability aspect of the problem of competing risks. PNAS.
- [Varn 2022](https://doi.org/10.1016/j.cell.2022.04.038). Glioma progression is shaped by genetic evolution and microenvironment interactions. Cell.
- [Wijeratne 2023](https://doi.org/10.1162/imag_a_00010). The temporal event-based model: learning event timelines in progressive diseases. Imaging Neurosci.

Coverage: apart from Schill's thesis, his slides, the oMHN preprint and the repository, which were read directly, the papers marked as read came as an automatic summary of their full text, not the text itself, so check an exact number against the paper before reusing it. The classic statistics papers marked "not read in full" were not reachable in full; the mathematical claims rest on the derivations and numerical checks of sections 1–2, not on them. Preprints from the last few weeks may be missing, since arXiv itself was not searched.
