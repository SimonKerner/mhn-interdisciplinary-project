# Instructions for Claude Code (local runs)

This repository is the Interdisciplinary Project (TU Wien) on **survival Mutual Hazard Networks (sMHN)**:
Schill's MHN with a death event (thesis §6.2), tested against Cox regression on TCGA-LUAD and METABRIC ER+.
Main supervisor: Dr. Rudolf Schill. Read `README.md` for the model, `docs/roadmap_2026-12-11.md` for what to do
next, `docs/clock_evidence_2026-12-11.md` for why the clock κ cannot be learned from survival data.

## Setup (once)

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # mhn 1.2.3 needs Python 3.11-3.12, numpy<2, scipy<1.15
pip install -r requirements-lock.txt
pip install -e . --no-deps
pytest -q                                               # must pass before and after every change (~1-2 min)
python scripts/download_data.py                         # cBioPortal -> data/raw/ (never committed)
```

macOS python.org builds: run `Install Certificates.command` or `export SSL_CERT_FILE=$(python -m certifi)`.

## Conventions (do not change)

- Genotype state index `s = Σ_j x_j 2^j` (event 0 = least significant bit); column convention `Q[y, x]` = rate
  x → y, columns sum to 0, `dp/dt = Q p`. Q is never built densely inside likelihoods (structured products).
- Time in **years** from diagnosis; κ in **per year**; MHN rates are dimensionless (relative to the diagnosis
  rate of the event-free tumour). The oMHN is `log_theta` with n + 1 rows; the dynamics after diagnosis use
  `log_theta[:-1]`, never the equivalent cMHN.
- Censoring, delayed entry and sampling are the **observation scheme**, never events of the chain.
- Seeds are derived from the data-generating settings (see `scripts/wp3_simulation.py`); keep runs resumable.
- Data are never committed; small result summaries in `results/` are.

## Rules for working here

1. **Gates.** Do not fit models to real data for comparison (WP4) or interpret real-data results before gate G1
   (`docs/analysis_plan.md` signed off) and gate G3 (simulation study done). Exploratory real-data runs must be
   labelled EXPLORATORY.
2. **Decisions belong to the user and the supervisor.** Do not change the entries of `docs/analysis_plan.md`
   on your own; propose changes and ask. The proposed defaults are in `docs/roadmap_2026-12-11.md` §2.
3. **Every new feature gets a test** against an independent reference (dense `scipy.linalg.expm`, statsmodels,
   lifelines, finite differences). Tolerances as in the README's G2 table.
4. **Long runs:** before a WP3 study, say how many replicates and the expected time (each main study 2–3 h with
   6 workers on an M1/M3 Pro). Use `--reps 2` for a quick version first. Run one study at a time.
5. Report numbers only from runs you made; record the commit, the command and the seed with each result.
6. Work on a branch and open a pull request; do not push to `main`.

## Task list (in order; details and acceptance criteria in `docs/roadmap_2026-12-11.md`)

1. **Review features of 10 Dec** (roadmap §1). If `smhn_main_4c4d374_2026-12-10.patch` exists locally:
   `git apply --check` then `git apply`, run `pytest -q` (expect 81 passed). Otherwise implement the table of §1
   one feature per commit, each with its test: background hazard, delayed entry, κ = 0 closed form,
   predictions + quantiles, observed information, td-AUC + calibration, Weibull/Gompertz PH, JAX stage 1,
   `shift_holding_times`, the `wp3_simulation.py summary` fix.
2. **Draft gate G1**: update `docs/analysis_plan.md` with the proposed defaults of roadmap §2 marked
   "PROPOSED", and list the open questions; then stop and ask the user to confirm with the supervisor.
3. **WP3 studies** (roadmap §3), after G1 is agreed: add `[study.metabric_bg]`, `[study.constant_baseline]`
   with a rising other-cause hazard, `[study.null_bounded]`, `[study.gauge_shift]` to `configs/simulation.toml`;
   run each with `--reps 2` first, then fully; `python scripts/wp3_simulation.py summary`.
4. **Optional (only if the supervisor agrees): simulated repeat genotypes.** Add an observation type "genotype at
   time t" to the simulator and a pair likelihood factor `[M e^{tA}]_{y,x0}` (A the alive sub-generator,
   M per-event misclassification); check against `scripts/clock_information.py` (one exact 1-year pair at
   κ = 0.1: information 41.7) and report bias/coverage of κ for 15, 50, 150 pairs.
   *Simulation done on branch `research/clock-identifiability`:* `smhn.timed`, `tests/test_timed.py`,
   `scripts/clock_feasibility_study.py`, results in `results/clock/feasibility/`, write-up in
   `docs/proof_and_feasibility_2026-12-11.md`. Any use of real dated genotypes still needs the supervisor's
   agreement and gates G1 and G3, and is EXPLORATORY until then.
5. **WP4** (after G3): the model ladder of roadmap §4 on the frozen folds; write tables and figures from one
   pipeline script into `results/`.

## Useful commands

```bash
pytest -q                                              # unit + acceptance tests
pytest -q -m slow                                      # simulation-based tests
python examples/quickstart.py                          # whole chain on simulated data
python scripts/phase0_cohorts.py && python scripts/phase0_checks.py
python scripts/wp3_simulation.py run smoke --workers 4 # 5-minute end-to-end check of a code change
python scripts/wp3_simulation.py run <study> --workers 6 [--reps 2]
python scripts/wp3_simulation.py summary
python scripts/clock_information.py --skip-survival    # clock information: pairs and checks (< 1 min)
python scripts/clock_information.py                    # incl. survival information (≈ 5–10 min)
```
