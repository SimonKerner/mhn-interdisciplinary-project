# Survival Mutual Hazard Networks (sMHN)

Joint modelling of cancer progression and patient survival with Mutual Hazard Networks.
Interdisciplinary Project in Data Science, TU Wien (Simon Kerner; main supervisor Dr. Rudolf Schill, ETH Zurich BSSE).

The project implements Schill's idea of adding **death as one more event of an MHN**
(thesis ch. 6; slides of 28 May 2025): the progression network learned from tumour genotypes keeps running
after diagnosis at calendar speed κ, death is an absorbing state reached at a genotype-dependent rate, and the
survival curve follows from the matrix exponential of the chain. It is tested against Cox models on
TCGA-LUAD and METABRIC ER+.

## Model

Patient *k* is diagnosed with genotype *x* (n binary events), covariates *z* and baseline stratum *s*
(e.g. stage group). While alive, event *i* occurs at rate κ·λᵢ(x) with λᵢ(x) = exp(θᵢᵢ + Σⱼ θᵢⱼ xⱼ), and death
at rate

    h(t, x) = b_s(t) · exp(γᵀz) · exp(α + βᵀx),    b_s piecewise constant (stratified).

With A(t) = κ Q_θ − b_s(t) exp(γᵀz) diag(μ), the survival is S(t | x) = 1ᵀ exp(∫A) e_x and the density
f(t | x) = b_s(t) exp(γᵀz) μᵀ exp(∫A) e_x (collapsed 2ⁿ + 1 state form of Schill's expanded chain).
At κ = 0 the model is a piecewise-exponential proportional-hazards model, which is how it is checked against
standard software. θ comes from an oMHN (Schill et al. 2024) fitted with [`mhn`](https://github.com/spang-lab/LearnMHN);
its progression rows `log_theta[:-1]` drive the dynamics after diagnosis.

## What is implemented

| Plan item | Module |
| --- | --- |
| State space, structured Q products (no dense Q) | `smhn.generator` |
| Stage 1: oMHN/cMHN with `mhn` (unrounded, polished), same objective in JAX | `smhn.progression`, `smhn.crosssection` |
| Survival likelihood: uniformization with adaptive terms per step, strata, piecewise baseline, covariates, κ ≥ 0; exact gradients (JAX) for α, β, γ, log b, κ and all of θ | `smhn.survival` |
| Two-stage and joint fits, bounded κ with several starts, κ profile likelihood and boundary LR test | `smhn.fit` |
| Exact cohort simulation (Gillespie), reverse-KM censoring, frailty | `smhn.simulate` |
| Simulation study: truths calibrated to the cohorts, replicates, summaries (WP3) | `smhn.study` |
| Phase-0 data checks: hazard over time, reverse Cox, events by group (WP1) | `smhn.phase0` |
| Cox / KM baselines; Uno's C, IPCW Brier, IBS | `smhn.baselines`, `smhn.metrics` |
| cBioPortal download with manifest, TCGA-LUAD / METABRIC cohorts, event matrices, folds | `smhn.data`, `smhn.folds`, `configs/cohorts.toml` |

Status per work package, acceptance-test results and findings: [`docs/implementation_notes.md`](docs/implementation_notes.md).
Decisions to freeze at gate G1: [`docs/analysis_plan.md`](docs/analysis_plan.md).
Next steps in order: [`docs/roadmap_2026-12-11.md`](docs/roadmap_2026-12-11.md); instructions for running the
work with Claude Code locally: [`CLAUDE.md`](CLAUDE.md). Why κ cannot be learned from survival data and which
data could identify it: [`docs/clock_evidence_2026-12-11.md`](docs/clock_evidence_2026-12-11.md), reproduced by
`python scripts/clock_information.py`. Proofs of these limits, adversarial tests of the engine, the dated-genotype
likelihood (`smhn.timed`) and a simulation of learning κ from dated pairs:
[`docs/proof_and_feasibility_2026-12-11.md`](docs/proof_and_feasibility_2026-12-11.md).

## Installation

`mhn` 1.2.3 needs Python 3.11–3.12, numpy < 2 and scipy < 1.15.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt      # pinned versions used for the tests
pip install -e . --no-deps
pytest -q                                 # unit and acceptance tests (about 1-2 minutes)
```

On macOS with a python.org Python, the cBioPortal download fails with `CERTIFICATE_VERIFY_FAILED` until the
installer's `Install Certificates.command` has been run; alternatively `pip install certifi` and
`export SSL_CERT_FILE=$(python -m certifi)` before downloading.

## Quick start

```python
import numpy as np
from smhn import Baseline, SurvivalData, SurvivalEngine
from smhn.progression import fit_progression
from smhn.fit import fit_two_stage, profile_kappa, profile_interval

stage1 = fit_progression(X, kind="oMHN", penalty="SYM_SPARSE")         # X: N x n binary genotypes
data = SurvivalData(X, time_years, died, Z=covariates, stratum=stage)   # stratum coded 0, 1, ...
engine = SurvivalEngine(data, Baseline(cuts=(0, 0.5, 1, 2, 3), n_strata=4))
fit = fit_two_stage(engine, stage1.log_theta, kappa_max=2.0)            # theta = log_theta[:-1] is used
profile = profile_kappa(engine, stage1.theta)                           # grid 0, .05, .1, .25, .5 per year
print(fit.params.as_dict(), profile_interval(profile))
```

`examples/quickstart.py` runs the whole chain on simulated data (stage 1, two-stage, joint, κ profile, held-out
Uno's C and integrated Brier score).

## Data

```bash
python scripts/download_data.py           # cBioPortal study archives -> data/raw/<study>/ (+ manifest.json)
python scripts/phase0_cohorts.py          # flow charts and candidate event frequencies -> results/
python scripts/phase0_checks.py           # checks B1-B4 and the hazard over time -> results/
```

Data are never committed. Every download records URLs, SHA-256 checksums and the UTC time.

## Simulation study (WP3, gate G3)

```bash
python scripts/wp3_simulation.py calibrate               # truths calibrated to the cohorts -> results/wp3/
python scripts/wp3_simulation.py run smoke --workers 4   # development check, about 5 min
python scripts/wp3_simulation.py run power --workers 6   # one study of configs/simulation.toml (resumable)
python scripts/wp3_simulation.py summary                 # type-I error, power, coverage, bias -> results/wp3/
python scripts/wp3_paired.py results/wp3/power.jsonl results/wp3/oracle.jsonl   # two studies on the same cohorts
python scripts/wp3_prediction.py run --workers 2         # simulated held-out prediction: sMHN vs Cox vs truth
python scripts/wp3_information.py run --kappa 0.1        # information about kappa per patient -> N for 80 % power
```

Run one study at a time with 6 workers (each uses about 3 cores); an interrupted run continues where it
stopped. Each main study (score, power, power_large, power_2000, oracle, constant_baseline, frailty,
metabric) takes at most 2-3 h on an M1 Pro; `--reps 2` gives a quick version of any study. Replicate numbers
and the pairing of studies by shared seeds are explained in `configs/simulation.toml`.

## Tests (gate G2)

| | Check | Tolerance |
| --- | --- | --- |
| A1 | joint gradients (all of θ incl. ω, α, β, γ, log b, κ) vs finite differences | 1e-6 |
| A2 | joint fit at κ = 0 equals the two-stage fit | 1e-6 |
| A3 | engine vs dense matrix exponentials | 1e-10 |
| A5 | collapsed form vs Schill's expanded form | 1e-12 |
| B1 | κ = 0 vs Poisson GLM on split data (statsmodels) | 2e-5 (estimates) |
| B2 | κ = 0 vs `lifelines.PiecewiseExponentialFitter` | 1e-5 |

plus `mhn` equivalence of the stage-1 objective, simulator vs model survival, parameter recovery, metrics vs
scikit-survival, the cohort loader and the folds.

## Repository layout

```
src/smhn/            package (generator, crosssection, progression, survival, fit, simulate, metrics, baselines, folds, data/)
tests/               acceptance and unit tests; tests/reference.py = slow dense reference implementations
configs/cohorts.toml cohort definitions (proposed, frozen at G1)
scripts/             download, Phase-0 cohort summary, benchmark
examples/            quick start on simulated data
docs/                implementation notes, analysis plan (G1)
```

## References

- Schill R, Solbrig S, Wettig T, Spang R. Modelling cancer progression using Mutual Hazard Networks. *Bioinformatics* 36(1):241–249, 2020.
- Schill R. *Mutual Hazard Networks: Markov chain models of cancer progression.* Dissertation, Universität Regensburg, 2022 (ch. 6).
- Schill R, Klever M, Lösch A, et al. Overcoming observation bias for cancer progression modeling. RECOMB 2024, LNCS 14758:217–234.
- Vocht S, Hu YL, Lösch A, et al. `mhn`: a Python package for analyzing cancer progression with Mutual Hazard Networks. *Bioinformatics Advances* 6(1):vbaf283, 2026.
- Liu J, et al. An integrated TCGA Pan-Cancer clinical data resource (TCGA-CDR). *Cell* 173(2):400–416, 2018.
- Uno H, et al. On the C-statistics for evaluating overall adequacy of risk prediction procedures with censored survival data. *Stat Med* 30(10):1105–1117, 2011.
- Graf E, et al. Assessment and comparison of prognostic classification schemes for survival data. *Stat Med* 18:2529–2545, 1999.
