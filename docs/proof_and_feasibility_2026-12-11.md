# The clock κ: proofs of the limits, attempts to break the engine, and a route that works

11 December 2026, branch `research/clock-identifiability` (builds on PR #4, `docs/clock_evidence_2026-12-11.md`).
Everything below is mathematics or simulation. No model was fitted to real data, so gates G1 and G3 are untouched.

## Bottom line

1. **The limitation is real, and it is a limit of the data.** A cross-section at diagnosis carries no information
   about time at all (L1). Survival data carry information about κ only through the genotype's effect on death:
   none when that effect is zero (L3), and for TCGA-LUAD about 0.06–0.1 units per patient once the baseline is
   estimated, 430 to 660 times less than one genotype re-measured a year later (41.7). An independent
   Monte-Carlo check with the repository's engine reproduces these numbers (§5). The clock is not irrelevant to
   survival: with the baseline held fixed, κ = 0.1 instead of 0 lowers predicted 5-year survival by 5–6
   percentage points on average and by up to 12 for single genotypes. But most of that shift looks like a
   baseline hazard that rises with time, which is why the information falls 8- to 13-fold once the baseline (and
   β) are estimated. For the genotype, κ is everything: 0.43 new events per tumour within a year at κ = 0.1,
   none at κ = 0.
2. **One dated genotype per patient removes it.** On the MHN's acyclic state space, the genotype distribution
   at one known time after diagnosis determines the whole post-diagnosis generator (P3, proved below). With the
   network from the cross-section, κ and the gauge δ then follow by least squares. Pairs and cross-section need
   each other (P2).
3. **It works in simulation at sizes that exist.** On the TCGA-LUAD truth, 50 dated pairs give κ without bias at 19 %
   RMSE, and 150 pairs at 12 %; the 95 % intervals cover 93–97 %. Misread genotypes, deaths before resampling and
   biopsies timed by the tumour's risk each bias the naive estimate (−9 %, −22 % in a lethal stress test, +17 %),
   and each bias disappears once the likelihood models how the sample arose. Ten event-specific speeds can be
   estimated from 150 pairs. With the network estimated from a cross-section, κ alone is right only in the gauge
   that actually carries the clock; the wrong one moves κ̂ by a factor of 2.4–2.7, and the pairs reject it in
   85–100 % of studies. Public cohorts hold pairs at this scale (152 dated MSK primary–metastasis pairs, 143 GENIE
   BPC NSCLC patients with repeat tests).
4. **Nothing broke the engine.** 23 adversarial tests of the survival engine (exact identities, eight extreme
   regimes against dense `expm`, edge cases, gradients in hard regimes) found no defect. The new `smhn.timed`
   module passes 9 reference tests, and the whole suite passes (107 tests). The one failure seen on the way was
   XLA's CPU JIT running out after many compilations in one process; `tests/conftest.py` now clears JAX's
   compiled code after each test module.
5. **What is not shown** (§8): lineage (a metastasis is not a later sample of the primary), treatment-specific
   speeds, misclassification of the first genotype, transport of κ between cohorts, and any real-data result.

## 1. Setting

n events, genotype x ∈ {0,1}ⁿ, state index Σ x_j 2^j, column convention (`Q[y, x]` = rate x → y).

- MHN: rate of x → x + e_i (x_i = 0) is exp(θ_ii + Σ_{j≠i} θ_ij x_j); Q_θ has columns summing to zero.
- oMHN: diagnosis at rate u(x) = exp(ωᵀx); the genotype at diagnosis has p_D = U(U − Q_θ)⁻¹ e_∅, U = diag(u).
- After diagnosis, in calendar years: progression G = κ Q_θ E_δ with E_δ = diag(exp(δᵀx)); death at rate
  b(t) c μ(x), μ(x) = exp(α + βᵀx); A(t) = G − b(t) c diag(μ); S(t | x0) = 1ᵀ 𝒯exp(∫₀ᵗ A) e_{x0}.
- Gauge (theorem T8): (θ_ij, ω_j) → (θ_ij + δ_j, ω_j + δ_j) for i ≠ j leaves p_D unchanged. δ = 0 is the
  oMHN's own representation, δ = −ω the equivalent cMHN's. Which one moves at speed κ after diagnosis is not
  something the cross-section can say.

## 2. The limits, proved

**L1. The cross-section is blind to time.** For every state-dependent speed s(x) > 0, S = diag(s), the pair
(Q S, U S) gives the same p_D as (Q, U).

*Proof.* U S (U S − Q S)⁻¹ e_∅ = U S [(U − Q) S]⁻¹ e_∅ = U S S⁻¹ (U − Q)⁻¹ e_∅ = p_D. ∎

So p_D depends on (θ, ω) only through the jump chain, that is through the ratios q_i(x)/u(x) =
exp(θ_ii + Σ_{j≠i} (θ_ij − ω_j) x_j). These are n² combinations of n² + n parameters, and none of them has a
unit of time. Test: `test_L1_*` (five random networks, |Δp| < 1e-13; a cMHN, whose observation rate is constant,
is invariant only under a constant speed).

**L2. Exactly the gauge is lost.** The Jacobian of p_D with respect to (θ, ω) has rank n², and its null space
is spanned by the n gauge directions (random networks, n = 5 and 6). With L1's bound, the cross-section
identifies locally everything except δ. Test: `test_L2_*`.

**L3. No genotype effect on death, no information about κ.** If β = 0, then S(t | x0) = exp(−c e^α B(t)) with
B(t) = ∫₀ᵗ b, for every κ, θ and x0.

*Proof.* A(t) = κ Q − b(t) c e^α I. The identity commutes with Q, so the propagator is
e^{κ t Q} · exp(−c e^α B(t)), and 1ᵀ e^{κ t Q} = 1ᵀ because 1ᵀ Q = 0. ∎ Test: `test_L3_*`.

**L4. The death channel is a bottleneck.** The observed (T, Δ) is a function of the complete record (genotype
path, T, Δ). By the data-processing inequality for Fisher information ([Zamir 1998](https://doi.org/10.1109/18.669301)
(not read in full)), I_{(T,Δ)}(κ) ≤ I_path(κ) = E[∫₀ᵀ Λ(X_u) du] / κ, where Λ(x) is the total MHN exit rate of x.
(The complete-data score is N_T/κ − ∫₀ᵀ Λ(X_u) du, with N_T the number of events, and E N_T = κ E ∫ Λ.) Test:
`test_L4_*`: for three random networks the survival information is below half the path bound.

**How small, for TCGA-LUAD at κ = 0.1 per year** (`scripts/clock_information.py`, PR #4): one genotype re-measured
exactly after one year carries 41.7 units of information about κ (31.3 with 15 % false negatives and 0.5 %
false positives). One patient's survival carries 0.82 units if everything else is known, 0.097 if the baseline
hazard is estimated and 0.063 if β is estimated too. Detecting κ = 0.1 against κ = 0 with 80 % power takes
about 15–20 dated pairs by the Wald approximation (with exact genotypes a single new event already rejects κ = 0,
so arm A of §6 does better), or 6,400–9,900 patients with survival alone (WP3's simulation: about 5,600).

## 3. What removes the limit

**P1. A genotype seen at a known time detects a change of speed.** ∂/∂κ [e^{s κ Q}]_{y,x0} = s [Q e^{s κ Q}]_{y,x0},
which is not zero in general. Test: `test_P1_*`.

**P2. Pairs need the cross-section.** Dated pairs see only G = κ Q_θ E_δ = Q_{θ'} with θ'_ii = θ_ii + log κ and
θ'_ij = θ_ij + δ_j. They cannot separate κ from the base rates and never see ω (rank p − 1 − n). Pairs and the
cross-section together have full rank n² + n + 1 (n = 4, 5). Test: `test_P2_*`.

**P3. One dated time point determines the clock.** (a) For any s > 0, P(s) = e^{sG} determines G within the
generators that only add events. (b) Given θ in any gauge, the rates of G out of the empty genotype and the n
singletons give log κ and δ by least squares. κ does not depend on the gauge; δ does (δ_cMHN = δ_oMHN + ω).

*Proof.* (a) Order the states by their number of events. G is triangular in that order (G[y, x] ≠ 0 only for
y = x or y = x + e_i), so its spectrum is its real diagonal, and P(s) is triangular with positive diagonal
e^{s G_xx}. A matrix with no eigenvalue on (−∞, 0] has exactly one logarithm whose eigenvalues all lie in the
strip |Im z| < π, the principal logarithm ([Higham 2008](https://doi.org/10.1137/1.9780898717778) (not read in
full)). Any generator G' of the same kind with e^{sG'} = P(s) is triangular in the same order with a real
spectrum, so s G' lies in that strip and equals the principal logarithm: G' = G. (The embedding problem for
general generators can have several or no solutions ([Israel 2001](https://doi.org/10.1111/1467-9965.00114)
(not read in full)); the accumulation structure is what makes it unique here.) (b) For x_i = 0,
log G[x + e_i, x] − θ_ii − Σ_j θ_ij x_j = log κ + δᵀx. Over x ∈ {∅, e_1, …, e_n} the design (1, xᵀ) has full
column rank n + 1. A gauge change adds δ' to the off-diagonal columns of θ and leaves θ_ii alone, so the same
rates return the same log κ and δ − δ'. ∎

Two remarks that carry P3 to the data at hand. Misclassification of the later genotype with known per-event
rates (false negatives f_n, false positives f_p, f_n + f_p < 1) multiplies P(s) by the emission matrix, a
Kronecker product of the 2 × 2 matrices [[1 − f_p, f_n], [f_p, 1 − f_n]] with determinant 1 − f_n − f_p ≠ 0, so it
is invertible and (a) still applies. Death before the later sample (death rate constant over (0, s)): the
living part of the chain has the sub-generator A = G − diag(death rate), triangular in the same order and with
the same off-diagonal entries as G. Among survivors one sees each column of e^{sA} divided by its sum, which is
the survival probability that the survival data estimate; (a) then applies to A. Test: `test_P3_*` (n = 4: G
back from P(s) at s = 0.3, 2 and 5 to 1e-7 relative; κ and δ to 1e-7 in both gauges).

What P3 does not cover: a sampling time that depends on the genotype (biopsy at relapse). Then the fixed-time
likelihood is wrong, and the sample has to be modelled as an observation event of the chain with its own
state-dependent rate; arm D of §6 does that.

## 4. Attempts to break the engine

`tests/test_adversarial_engine.py` (23 tests, 101 s) attacks the survival engine `smhn.survival` with
identities that must hold to rounding error and with regimes where a careless implementation fails, always
against dense `scipy.linalg.expm` (`tests/reference.py`):

- **Exact identities.** A calendar speed is a shift of the base rates (κ Q_θ = Q_{θ + log κ·I}; κ = 0.05, 0.7,
  6). A change of time unit (months, days) changes the log-likelihood only by the Jacobian. Relabelling the
  events, the step size `dt_max` and the chunk size change nothing; patients add up; θ has no effect at κ = 0
  (gradient below 1e-15).
- **Extreme regimes, against dense matrix exponentials.** Hazard ratios scaled by 4, κ = 25, follow-up of 40
  years, times of 1e-4 years, strong promotion (θ scale 2.5), strong inhibition (−6), death rates of 1e-4 and 5
  per year.
- **Edge cases.** A grid too coarse for a stiff generator is refused (`FloatingPointError`), never truncated;
  a genotype with every event present leaves only death; S(t) is monotone and its density integrates to
  S(t₁) − S(t₂); gradients match finite differences in hard regimes (κ up to 8, β scaled by 3), θ entries
  included.

No defect was found in `src/smhn`. The only behaviour that looked like a failure, the refusal of a grid that
would need more than 1,024 uniformization terms, is the designed one; with `dt_max = 0.02` the same case
matches the dense reference.

The new module `smhn.timed` has its own tests (`tests/test_timed.py`, 9 tests): transient probabilities and
their derivatives along κ, δ and the event speeds against dense `expm` and finite differences (1e-12 and 1e-7);
the fixed-time likelihood with and without death and misclassification, and its gradients; the likelihood for
genotype-triggered sampling; the simulator against exact genotype distributions under death selection and the
exact fraction never sampled under triggered sampling; and the refusal of generators far too stiff for the
data's times (so that an optimiser probing absurd parameters backs off instead of hanging).

## 5. Independent check of the survival information

`scripts/check_survival_information_mc.py` (commit 7142d12, `--N 4000 --seed 20261211 --boot 200`) simulates
4,000 TCGA-LUAD patients with the WP3 simulator, takes each patient's score along κ and every nuisance direction
from the `smhn` survival engine by central differences, and forms the efficient information from their
empirical covariance. `scripts/clock_information.py` computes the same quantities analytically (exact
expectations over the 120 most likely starting genotypes).

| per patient | κ = 0.1: analytic | κ = 0.1: Monte Carlo (SE) | κ = 0: analytic | κ = 0: Monte Carlo (SE) |
|---|---|---|---|---|
| information, all else known | 0.819 | 0.816 (0.055) | 2.773 | 2.516 (0.218) |
| efficient, baseline estimated | 0.0965 | 0.106 (0.008) | 0.882 | 0.858 (0.097) |
| efficient, baseline and β estimated | 0.0627 | 0.071 (0.006) | 0.593 | 0.573 (0.074) |
| efficient, baseline, β and γ estimated | | 0.071 (0.006) | | 0.568 (0.073) |
| mean κ-score (should be 0) | | −0.009 (0.014) | | 0.004 (0.025) |

All agree within 1.5 bootstrap standard errors, and the κ-score has mean zero at the truth, so the engine's
likelihood and the simulator agree.

## 6. Feasibility: κ from dated genotypes, simulated

**Design.** Truth: the calibrated TCGA-LUAD network of the WP3 study (`results/wp3/truth_tcga_luad.json`, 10
events, oMHN) and its death row. Each simulated patient's genotype at diagnosis is drawn from the oMHN
cross-section; after diagnosis it progresses at κ Q_θ per year (δ = 0 unless stated) and is sequenced again
s ~ U(0.5, 2) years later (the MSK primary–metastasis pairs are a median 11.9 months apart). Estimation uses
`smhn.timed`: the exact likelihood, κ on the log scale within [1e-5, 5], profile-likelihood 95 % intervals when κ
is the only parameter and Wald intervals on the log scale otherwise. Every replicate's seed is derived from the
arm, the cell's settings and the replicate number, so any replicate can be rerun alone. Each arm ran first with
2 replicates per cell, then in full: 300 studies per cell in A and B, 200 in C, 100 in E, 150 in D, 40 in F
(`python scripts/clock_feasibility_study.py run <arm> --reps R --workers 2`; 617 of the 2,700 replicates of A ran
at commit d88cb2e, everything else at f483e48; the estimators are the same, the later commits cached the truth,
widened one bound of arm D and added the tables). Per-replicate results: `results/clock/feasibility/*.jsonl`;
summaries: `summary.csv`, `tables.md`.

![Learning the clock from dated genotype pairs](../results/clock/feasibility/figure_feasibility.png)

*Figure.* Learning the clock from dated genotype pairs (simulated; TCGA-LUAD truth). **a**, Estimated κ relative to
the truth with exact genotypes and the network known; 300 simulated studies per box. **b**, κ = 0.1 per year and
150 patients per study, with one complication of real data each, ignored (grey) or modelled (orange): misread
second genotypes (15 % false negatives, 0.5 % false positives; 300 studies), deaths before resampling (10 times
LUAD's death rate and 3 times β, about 39 of 150 patients alive at resampling; 200 studies), biopsy timed by the
tumour's risk (trigger strength ρ = 3; 150 studies). Boxes: quartiles and median; whiskers: 5th and 95th
percentiles; dashed line: the truth. Drawn from `results/clock/feasibility/*.jsonl`.

### A. Exact genotypes, network known

| κ | pairs | reps | mean | median | bias | RMSE | RMSE % | coverage % | new events seen | P(reject κ = 0) % |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 15 | 300 | 0.052 | 0.049 | 0.0021 | 0.0272 | 54 | 93.3 | 4.0 | 96.7 |
| 0.05 | 50 | 300 | 0.050 | 0.051 | 0.0001 | 0.0134 | 27 | 95.0 | 13.3 | 100.0 |
| 0.05 | 150 | 300 | 0.050 | 0.050 | 0.0004 | 0.0082 | 16 | 93.7 | 39.9 | 100.0 |
| 0.1 | 15 | 300 | 0.107 | 0.106 | 0.0074 | 0.0405 | 40 | 93.7 | 8.1 | 100.0 |
| 0.1 | 50 | 300 | 0.100 | 0.099 | -0.0002 | 0.0185 | 19 | 97.0 | 25.4 | 100.0 |
| 0.1 | 150 | 300 | 0.100 | 0.100 | -0.0003 | 0.0116 | 12 | 93.7 | 76.5 | 100.0 |
| 0.25 | 15 | 300 | 0.249 | 0.242 | -0.0011 | 0.0599 | 24 | 96.3 | 17.5 | 100.0 |
| 0.25 | 50 | 300 | 0.249 | 0.251 | -0.0006 | 0.0331 | 13 | 95.7 | 58.5 | 100.0 |
| 0.25 | 150 | 300 | 0.251 | 0.252 | 0.0011 | 0.0190 | 8 | 95.0 | 176.5 | 100.0 |

The estimate is unbiased to within 7 % at 15 pairs and 1 % at 50 or more, and the 95 % profile intervals cover
93–97 % (the Monte-Carlo standard error of a coverage near 95 % with 300 studies is 1.3 points). At κ = 0.1 the
relative RMSE falls from 40 % (15 pairs) to 19 % (50) and 12 % (150). The RMSE at 150 pairs, 0.0116, corresponds
to about 50 units of information per pair, in line with 41.7 for an exact one-year pair and a mean interval of
1.25 years. With exact genotypes one new event already rejects κ = 0; that happens in 96.7 % of studies with
15 pairs at κ = 0.05 and in every other study.

### B. Misread second genotype

| pairs | reps | sampled | estimator | mean | median | bias | RMSE | RMSE % | coverage % |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 300 | 50.0 | modelled | 0.099 | 0.097 | -0.0010 | 0.0233 | 23 | 94.3 |
| 50 | 300 | 50.0 | naive | 0.091 | 0.089 | -0.0091 | 0.0215 | 22 | 91.3 |
| 150 | 300 | 150.0 | modelled | 0.099 | 0.098 | -0.0008 | 0.0125 | 13 | 96.0 |
| 150 | 300 | 150.0 | naive | 0.091 | 0.090 | -0.0089 | 0.0137 | 14 | 88.3 |

- 50 pairs: the likelihood-ratio test of κ = 0 (modelled errors) rejects in 100.0 % of replicates.
- 150 pairs: the likelihood-ratio test of κ = 0 (modelled errors) rejects in 100.0 % of replicates.

Ignoring the errors (taking the union of both genotypes) biases κ down by 9 %, and the bias does not shrink with
more pairs: coverage falls to 88 % at 150 pairs. The model with the error rates is unbiased (−1 %) and covers
94–96 %. Its likelihood-ratio test of κ = 0 rejects in every study.

### C. Death before the second sample

| death rate × | β × | reps | sampled | estimator | mean | median | bias | RMSE | RMSE % | coverage % |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 200 | 137.6 | modelled | 0.099 | 0.099 | -0.0009 | 0.0118 | 12 | 96.0 |
| 1 | 1 | 200 | 137.6 | naive | 0.098 | 0.098 | -0.0017 | 0.0117 | 12 | 96.0 |
| 10 | 3 | 200 | 38.8 | modelled | 0.102 | 0.098 | 0.0020 | 0.0261 | 26 | 95.5 |
| 10 | 3 | 200 | 38.8 | naive | 0.078 | 0.076 | -0.0219 | 0.0295 | 30 | 84.5 |

With LUAD's own death rates 138 of 150 patients are alive at resampling, and ignoring death costs nothing (bias
−1 to −2 % either way). In the stress test (10 × the death rate, 3 × β) only 39 of 150 are alive; the survivors
are the slow progressors, and ignoring death biases κ down by 22 % (coverage 85 %). Conditioning on survival
removes the bias (+2 %, coverage 96 %).

### D. Biopsy timed by the genotype

| ρ | reps | sampled | estimator | mean | median | bias | RMSE | RMSE % | coverage % |
|---|---|---|---|---|---|---|---|---|---|
| 0.8 | 150 | 107.3 | modelled | 0.100 | 0.101 | -0.0003 | 0.0135 | 14 | 94.7 |
| 0.8 | 150 | 107.3 | naive | 0.107 | 0.107 | 0.0074 | 0.0163 | 16 | 91.3 |
| 3 | 150 | 133.2 | modelled | 0.101 | 0.102 | 0.0009 | 0.0139 | 14 | 94.7 |
| 3 | 150 | 133.2 | naive | 0.117 | 0.119 | 0.0174 | 0.0238 | 24 | 78.0 |

- ρ = 0.8: estimated ρ has mean 0.834 (SD 0.356); sampled within 3 years: 107.3 of 150.
- ρ = 3: estimated ρ has mean 3.050 (SD 0.334); sampled within 3 years: 133.2 of 150.

When high-risk tumours are biopsied sooner, the pairs over-represent fast progression per unit of time, and the
fixed-time likelihood overestimates κ: by 7 % for a mild trigger (ρ = 0.8, coverage 91 %) and by 17 % for a
strong one (ρ = 3, coverage 78 %). Treating the biopsy as an observation event of the chain, with its own
genotype-dependent rate r(x) = r0 exp(ρ βᵀx) estimated along with κ, removes the bias (1 % or less, coverage
95 %) and recovers the trigger (mean ρ̂ 0.83 for 0.8 and 3.05 for 3, SD 0.33–0.36). Patients never biopsied
within the three-year window enter through the probability of not being sampled. This needs the form of r(x);
P3 does not cover genotype-dependent timing without such a model.

### E. Ten event-specific speeds

| event | mean | median | SD | coverage % |
|---|---|---|---|---|
| TP53_mut | 0.104 | 0.101 | 0.027 | 95.0 |
| KRAS_mut | 0.097 | 0.092 | 0.035 | 92.0 |
| KEAP1_mut | 0.099 | 0.100 | 0.032 | 98.0 |
| CDKN2A_del | 0.103 | 0.101 | 0.036 | 95.0 |
| STK11_mut | 0.111 | 0.104 | 0.040 | 94.0 |
| NKX2-1_amp | 0.090 | 0.091 | 0.034 | 99.0 |
| TERT_amp | 0.106 | 0.100 | 0.040 | 95.0 |
| EGFR_mut | 0.099 | 0.090 | 0.044 | 96.0 |
| NF1_mut | 0.097 | 0.099 | 0.043 | 97.0 |
| SMARCA4_mut | 0.107 | 0.104 | 0.048 | 94.0 |

From 150 pairs each of the ten speeds is estimated without material bias (means 0.090–0.111 for a truth of 0.1),
with SDs of 0.027–0.048, and the Wald intervals cover 92–99 % (100 studies). The SDs agree with the analytic
standard errors of `scripts/clock_information.py` (0.028–0.052). A two-fold difference between two events'
speeds would not be detected reliably at this size.

### F. Network estimated from a cross-section; which gauge moves at speed κ?

| truth | reps | estimator | mean κ | new events in 1 y (truth) | mean abs. error | LR test rejects this gauge % |
|---|---|---|---|---|---|---|
| cMHN gauge | 40 | κ only, oMHN gauge | 0.041 | 0.157 (0.167) | 0.098 | 85.0 |
| cMHN gauge | 40 | κ only, cMHN gauge | 0.097 | 0.162 (0.167) | 0.032 | 12.5 |
| cMHN gauge | 40 | κ and δ | 0.104 | 0.166 (0.167) | 0.070 | |
| oMHN gauge | 40 | κ only, oMHN gauge | 0.110 | 0.407 (0.417) | 0.059 | 12.5 |
| oMHN gauge | 40 | κ only, cMHN gauge | 0.269 | 0.387 (0.417) | 0.222 | 100.0 |
| oMHN gauge | 40 | κ and δ | 0.108 | 0.413 (0.417) | 0.121 | |

The network now comes from 2,000 simulated tumours (SYM_SPARSE oMHN), so it is known only up to the gauge δ
(L2), and the truth has to say which representation moves at speed κ after diagnosis: the oMHN's own (δ = 0) or
the equivalent cMHN's (δ = −ω). κ alone in the right gauge is close (κ̂ 0.110 and 0.097; mean absolute error of
the predicted new events per genotype 0.059 and 0.032). κ alone in the wrong gauge is off by a factor of 2.4–2.7
(κ̂ 0.269 and 0.041). The population mean of the predicted new events stays near the truth, but the error per
genotype is 3–4 times larger. Estimating κ and δ together is right in both cases (κ̂ 0.108 and 0.104). Its δ̂ is
centred on the truth: near 0 in the gauge that carries the clock and near ±ω̂ in the other, as P3 says. The cost
is about twice the per-genotype error of the right-gauge fit, and with the cMHN truth 14 % of the δ̂ components
hit the bound of ±3 (rare events with few transitions). With 150 pairs the likelihood-ratio test of δ = 0
rejects the wrong gauge in 85–100 % of studies and the right one in 12.5 %. That is above the nominal 5 %,
because δ also absorbs the error of the estimated network.

## 7. Reading the results

1. **The clock can be learned, from the right data.** The limit of survival data is mathematical (L1–L4) and
   severe: one dated pair carries what 430–660 survival patients carry. The estimator does what the information
   predicts: 50 pairs give κ to ±19 %, 150 to ±12 %. The public pairs (MSK LUAD organotropism, GENIE BPC NSCLC,
   TRACERx, GLASS; `docs/clock_evidence_2026-12-11.md` §4) are at that scale.
2. **How the second sample arose belongs in the model.** Each complication of real data biases the naive
   fixed-time likelihood, and each is removed by an exact term of the observation layer: an emission matrix for
   misread genotypes, conditioning on survival for deaths before resampling, and an observation event with a
   genotype-dependent rate for biopsies taken at relapse. All three stay inside the Markov chain; none makes
   sampling or censoring an event of the chain.
3. **The gauge is the remaining unknown, and dated pairs can settle it.** The cross-section cannot say whether
   the post-diagnosis dynamics follow the oMHN's representation or the cMHN's, and κ̂ differs by a factor of
   2.4–2.7 between the two. Fitting κ and δ together is free of the gauge, and a test of δ = 0 tells the two
   apart with 150 pairs. The repository's convention that the dynamics after diagnosis use the oMHN's
   `log_theta[:-1]` (`CLAUDE.md`) is exactly the choice δ = 0; it stays as it is, but it is an assumption that
   real pairs could test, and the analysis plan should state it as one.
4. **What the clock is for.** With the baseline held fixed, κ = 0.1 lowers predicted 5-year survival by 5–6
   points on average. But most of that shift has the shape of a baseline hazard rising with time, which is why
   survival data cannot separate the two (the efficient information is 8–13 times below the raw). The genotype's
   future depends on κ alone: at κ = 0.1 a tumour gains 0.43 new events within a year and 1.8 within five
   (`results/clock/survival_sensitivity_to_kappa.json`). A question such as "how soon will this tumour gain a
   resistance event?" needs the clock; a question about survival alone hardly does.

## 8. What this does not show

- **Lineage.** The public pairs are mostly primary tumour and metastasis (MSK, GENIE BPC) or primary and
  recurrence (TRACERx). A metastasis is a branch, not a later state of the primary; the right model is a
  metMHN-type chain with seeding ([Rupp 2024](https://doi.org/10.1093/bioinformatics/btae250) (not read in
  full)), with the timed observation applied to the metastatic branch.
- **Treatment.** κ after diagnosis is a speed under treatment. Event-specific speeds (arm E) are a start;
  treatment-specific speeds need treatment data and more pairs.
- **Misclassification of the first genotype and unknown error rates.** The study fixes x0 exactly and the
  error rates as known.
- **Transport.** A κ estimated in TRACERx or GENIE BPC applies to TCGA-LUAD only if the dynamics are the same;
  that is an assumption, not something the data can confirm.
- **Real data.** Any fit to real dated genotypes is EXPLORATORY until gates G1 and G3, and needs the supervisor's
  agreement (task 4 of `CLAUDE.md`).

## 9. Reproduce

```bash
source .venv/bin/activate
pytest -q                                                    # whole suite
pytest -q tests/test_identifiability.py tests/test_timed.py # L1–L4, P1–P3 and smhn.timed (< 5 s)
pytest -q tests/test_adversarial_engine.py                  # attempts to break the engine (about 2 min)
python scripts/check_survival_information_mc.py --N 4000 --seed 20261211 --boot 200   # about 3 min
python scripts/clock_survival_sensitivity.py --kappa 0.1    # under a minute
python scripts/clock_feasibility_study.py run core --reps 2 --workers 2              # quick version first
python scripts/clock_feasibility_study.py run <arm> --reps R --workers 6
#   R: core 300, misclass 300, death 200, speeds 100, triggered 150, stage1 40 (one arm at a time)
python scripts/clock_feasibility_study.py summary && python scripts/clock_feasibility_study.py tables
```

Run times with 2 workers on a 2-CPU cloud machine: core 14 min, misclass 11, death 11, speeds 11, triggered 47,
stage1 36. Seeds: each replicate's from `seed_for(arm, cell settings, replicate)` in the study script; the
Monte-Carlo check uses 20261211. Commits: 2075ab7 (tests of the limits and of the engine), 7142d12 (`smhn.timed`,
Monte-Carlo check), d88cb2e (P3, study), c89f9d4 and f483e48 (one bound of arm D, tables, caching), then this
write-up and the results.
