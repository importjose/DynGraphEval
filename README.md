# DynGraphEval

Research code for auditing elapsed-time encoding in temporal graph link-prediction models on [TGB](https://tgb.complexdatalab.com/).

> **Research status:** Phase 1 correctness and provenance work is active. Existing tgbl-wiki numbers are exploratory, not confirmatory. See [`docs/PHASE1_AUDIT.md`](docs/PHASE1_AUDIT.md) before interpreting results.

## Questions

- Does explicit elapsed time improve prediction beyond temporal neighbor selection and memory?
- Do learned time-encoder parameters help?
- How much temporal precision is useful?
- Do TGN, TGAT, and GraphMixer consume time differently?

The evaluator reports Standard MRR, Recency MRR, pre-test Return/Explore strata, and capped-K recency curves. These metrics currently use different candidate and eligibility populations; the protocol limitations are documented in the Phase 1 audit.

## TGAT recency study

From the checkout root, run `make help` to see available commands.
Install uv first, then use these commands for local development.

```bash
make setup             # Python 3.11, locked dependencies and training extras
make doctor            # Environment and device information
make test              # CPU regression tests
make data              # Fetch tgbl-wiki if missing and check both full masks
make check             # Both tests and data verification
make progress          # Follow latest full local run in place, Ctrl+C exits the viewer
make status            # Print one snapshot of the latest full local run
make hpc-study-plan    # Print the 12 conditions locally, without SSH or Slurm
```

The environment lives under `.venv/`. The dataset lives separately under
`data/datasets/tgbl_wiki/`. Override `LOCAL_DATA` to change the data directory.
Only explicit training targets launch experiments.
Run `make local-full` in a dedicated terminal for a fresh 50-epoch CPU job
(condition A, seed 0). This uses every training and test event. For checkpoint
selection every five epochs, it scores one fixed batch per 20 consecutive
validation batches (1,179 of 23,621 events on tgbl-wiki). Use
`make local-full LOCAL_VALIDATION=full` to score the entire validation split.
Full validation also saves both scores in `validation_comparison.jsonl` to
compare checkpoint rankings. The command displays progress directly. Keep its terminal open.
Each attempt gets its own log and checkpoints. Interrupted attempts are preserved
and `make local-full` always starts at epoch 1.

To recover an interrupted condition A CPU run, use
`make local-resume RUN=local-full-A-dge-tgat.<id>` with the directory name
from `data/runs/tgbl-wiki/tgat/seed0/`. Use the same `LOCAL_VALIDATION` mode.
Recovery writes a separate attempt, restores the optimizer and best checkpoint,
and repeats any validation due for the latest saved epoch before continuing.
Legacy snapshots lack RNG state. Their replacement seed and parent checkpoint
are recorded in `sampling.json`. New CPU snapshots include RNG state.
If a tracking server is unavailable, prefix the command with
`MLFLOW_TRACKING_URI="sqlite:///$PWD/data/recovery-mlflow.db"`.
 `make local-smoke` runs four
one-epoch CPU checks on small timestamp-complete prefixes. On a supported Mac
use `make local-smoke DEVICE=mps`. Outputs go under `data/runs/`.
See the [study handoff](docs/recency_explore_study/HANDOFF.md) for the
separate GPU smoke and full-matrix submission steps.

## Tracked local studies

Use `make mlflow-check` to query the tracking API and
`make local-mlflow CONDITION=B SEED=0` to train and test a single condition.
The second command checks the API before starting. The default server is
`http://localhost:5050`. Set `MLFLOW_SERVER` to override it. Conditions A/B use
nonhistorical negatives and C/D use historical negatives. A/C use learned time
and B/D use zero time. Seeds are 0, 1 and 2. Match the validation mode across jobs.
After evaluation, the launcher verifies the checkpoint and per-event file,
writes `strict_novelty.json`, and logs the strict test metrics to the training run.

### CPU training with GPU validation and testing

Run `make local-smoke DEVICE=hybrid` first. This checks all four conditions
and verifies the device used at each phase. For a fresh tracked job use
`make local-mlflow CONDITION=A SEED=2 DEVICE=hybrid`. The optimizer and
training parameters stay on CPU. Each validation uses a temporary MPS copy,
then the selected CPU checkpoint is loaded on MPS for testing. Both use joint
scoring. Results use `local-hybrid-` directories and the separate MLflow
experiment `dyngrapheval-hybrid-joint`. GPU validation can select a different
best epoch. Keep these results identified separately from legacy CPU runs.
Hybrid mode requires MPS and supports fresh jobs only.

### Training on Apple Silicon

For a small matched comparison, run `make compare-training`. It trains
condition A, seed 0 sequentially on CPU and MPS for three epochs using
5,000 training events, 100 validation events and 200 test events. Both
checkpoints are scored on CPU with joint scoring. Validation runs once at
the end. The command checks matching schedules and uses separate local
tracking databases under `data/benchmarks/`. This is a diagnostic only.

After `make gpu-check`, use `make local-mlflow CONDITION=A SEED=2 DEVICE=mps`
for a fresh job with MPS training, validation and testing. This uses joint
scoring, directories starting with `local-mps-` and the separate MLflow
experiment `dyngrapheval-mps-joint`. Use the same device and scoring mode
across all conditions in a comparison. CPU remains the default. The CPU
resume command cannot restore a GPU run.

## Test a saved TGAT checkpoint locally

Run one command from the project root. Each command shows live progress and
writes details to a new log. It never invokes training.

| Command | Scope |
| --- | --- |
| `make test-quick` | Exploratory sample of one complete timestamp group per 20 chronological groups |
| `make test-full` | All test events using the latest trained condition A checkpoint |
| `make test-resume` | Continue full scoring for the most recently cached checkpoint |

Append `RUN=local-full-A-dge-tgat.<id>` to select a specific run. All three
commands evaluate Standard, Frozen Recency and Online Recency using full
history. Quick and full results go into separate subdirectories under
`data/runs/tgbl-wiki/tgat/seed0/<run>/evaluations/`. Use full results for
reporting within a single scoring protocol. Standalone scores are saved to
`test-scores-joint.sqlite` after each batch.
Ctrl+C stops the foreground job. Restarting rebuilds history and replays
saved scores through the metrics. A changed checkpoint, dataset or scoring
implementation invalidates reuse. Legacy logs alone cannot restore scores.
The optional `make progress` viewer follows the training log, while these
standalone commands display their own progress.

### Checking TGAT score ties

Run `make gpu-check` from a Mac terminal with MPS access after completing
`make bench DEVICE=mps`. It replays the latest MPS benchmark checkpoint
without training. On the bounded wiki history, destinations with no prior
edges have identical inputs. The check requires their scores to match
exactly within each query. It does not require identical CPU and GPU weights.

New benchmarks, smoke runs and standalone evaluation use joint scoring.
TGAT with recent neighbors embeds positive and negative destinations together
and calls the link predictor once, preserving candidate order and the original
rank formula. The ongoing local CPU study (`local-full`, `local-resume`,
`local-mlflow`) pins `TGAT_SCORING=legacy` to match the earlier runs.
Do not pool joint and legacy metrics. Old caches remain separate.
Check `tgat_scoring` in metrics.json and `identity.validation_scoring` in
new controlled training manifests.

## Other supported workflows

HPC/Slurm is the primary workflow. Modal scripts are retained as a legacy deployment path under `deploy/modal/`.

```bash
# Environment
bash hpc/setup.sh

# CPU tests
.venv/bin/python -m unittest discover -s tests -v

# Phase 1 smoke matrix
make hpc-smoke

# Locked 11-cell seed-0 pilot (only after smoke validation)
make hpc-core-pilot

# Example baseline job
DATASET=tgbl-wiki SEED=0 sbatch hpc/slurm/train_tgn.sh

# Example elapsed-time bin job
DATASET=tgbl-wiki SEED=0 GRANULARITY=hour \
  sbatch hpc/slurm/train_tgn_time_scale.sh
```

Structured HPC attempts are stored as:

```text
runs/<dataset>/<variant>/seed<N>/<job-id>/
├── manifest.json
├── training_manifest.json
├── checkpoint.pkl
├── metrics.json
├── metrics.per_event.jsonl
├── run.log
└── trainer/
```

See [`docs/RUN_LAYOUT.md`](docs/RUN_LAYOUT.md) for artifact rules.

## Repository map

```text
models/                 model wrappers and training variants
evaluate/               evaluation and negative-candidate logic
hpc/                    primary local/Slurm execution path
deploy/modal/           legacy Modal deployment scripts
src/TGB_TPNet/          vendored upstream trainer
scripts/                analysis and migration utilities
tests/                  CPU regression tests
docs/                   protocol, audit, and paper plan
evidence/results/       curated historical JSON plus validity registry
archive/legacy-colab/   unsupported historical notebooks/configuration
runs/, results/         generated artifacts; ignored by Git
```

## Historical evidence

Curated legacy result JSON files are preserved under `evidence/results/`. Their validity is explicitly recorded in `evidence/results/registry.json`. Invalid artifacts are retained for auditability but excluded by the viewer by default.

```bash
uv sync --extra viewer
uv run streamlit run viewer.py
```

Do not infer that a time encoder caused an observed architectural difference from the historical tables alone. The current paper plan requires matched interventions, genuine paired seeds, complete eligibility accounting, and per-event evidence before causal claims.

## Research documentation

- [`docs/TIME_ENCODING_PAPER_PLAN.md`](docs/TIME_ENCODING_PAPER_PLAN.md) — ordered study and manuscript plan
- [`docs/PHASE1_AUDIT.md`](docs/PHASE1_AUDIT.md) — consolidated independent audit
- [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md) — causal history and metric rules
- [`docs/TIME_ENCODER_GUIDE.md`](docs/TIME_ENCODER_GUIDE.md) — implementation guide
- [`docs/BIN_OCCUPANCY_FINDINGS.md`](docs/BIN_OCCUPANCY_FINDINGS.md) — exploratory bin analysis
- [`docs/RUN_LAYOUT.md`](docs/RUN_LAYOUT.md) — run and artifact layout

## Environment

Python 3.11+ is required. Dependencies and optional groups are defined in `pyproject.toml`; `uv.lock` pins the resolved environment. GPU training requires a compatible CUDA PyTorch build, installed by `hpc/setup.sh` on the supported cluster path.

### Overnight CPU test replay

Run `make overnight-plan` to verify the four seed-2 hybrid checkpoints.
Run `make overnight` in a Mac terminal and keep it open. Two CPU tests
run at once and refill free slots. No training or validation runs.
Test scoring matches the legacy CPU implementation. The checkpoints were
selected by joint MPS validation. Original metrics and MLflow records stay
unchanged. See `data/overnight-cpu/queue.log`, individual logs such as
`A2.log`, and `A2/metrics.json` through `D2/metrics.json` in that folder.
Rerun the same command after an interruption to reuse saved scores and
skip verified jobs.

### Analyze the completed 12-run study

Run `make analysis` and open `reports/tgat-wiki/index.html`. Override
`LOCAL_DATA` or `ANALYSIS_OUT` to point to another data or output folder.
The analysis reads the CPU full results for seeds 0 and 1 and the legacy
CPU replay under `overnight-cpu` for seed 2. It checks checkpoint and event
hashes, pairing of training schedules, masks, validation subsets and test
candidate lists. No model is trained or scored. Separate CSVs contain the
input inventory, per-seed scores, paired differences, strict novelty counts
and paired editor bootstrap intervals. The editor resampling conditions on
the three fitted seeds. Explore means no strictly earlier editor–page pair.
The primary task is Online Recency on eligible Explore events. The two
primary effects are C minus A and (C minus D) minus (A minus B).

The candidate-size sensitivity check in `make analysis` uses strict first-time
Online Recency events. It keeps the original negatives for each query.
`candidate_counts.csv` contains the exact-count cells, `candidate_weights.csv`
gives the target mixes and `candidate_adjusted.csv` reports scores, paired
effects and longest-minus-shortest differences. Equal weighting includes
counts with at least 10 distinct editors in every band. This exploratory
support rule is separate from the primary full-sample analysis. The fixed-mix
editor bootstrap averages seeds before resampling editors across all bands.

### Amazon Reviews feasibility audit

From the repository root run `make review-audit`. The first run uses the
installed TGB downloader to populate `data/datasets/tgbl_review/` (or the
corresponding directory under `LOCAL_DATA`). Later runs use that cache.
No training, GPU, MLflow or HPC is involved.

Read `reports/tgbl-review/REPORT.md`. The same directory contains
`summary.json`, `inactivity.csv` and `candidate_counts.csv`. The audit counts
strict first-time user–product interactions, eligible shared-loss events,
timestamp-grouped batches, online and frozen recency support, and counts
with at least ten users per inactivity band. It assumes timestamps in
seconds. Equal-time reviews by a user are all excluded from alternatives.
Use training and validation support to decide whether time bands need
revision. The event ratios are workload indicators, not runtime estimates.

### Amazon Reviews preflight and smoke check

After `make review-audit`, use `make review-preflight` to check the original
TGB negatives against the real validation and test queries and write
`reports/tgbl-review/PREFLIGHT.md`. The study measures 1–6, 7–29, 30–89
and 90+ days since the last review. It treats all reviews at a timestamp
as simultaneous. The original Wikipedia hour bands stay unchanged.

The TGAT study separates user and product IDs by shifting every product by
one plus the maximum TGB user ID. Official sampler queries undo this shift
and restore it on every returned alternative. IDs never observed as positive
products remain available with empty history. This is a custom graph
representation. Preserve this distinction in any benchmark comparison.

Run `make review-smoke CONDITION=A DEVICE=hybrid` from the Mac terminal.
The default device is CPU. The command runs one condition for one epoch
on a timestamp-complete prefix of 10,000 training events, followed by one
validation day and one test day. Each validation scoring call handles up to
16 queries, without changing the selected day. The trainer still builds
full graph history. The evaluation prefix is for integration testing only.
The terminal prints the log path. Tracking uses a private SQLite database
under `data/benchmarks`. There is no HPC submission.

### Amazon Reviews on Athene

Run `make review-hpc` **on the login node** in a shared checkout of master.
It checks group membership, GPU inventory and Slurm's test submission, sets up
a missing environment, and prefetches tgbl-review v2 once. It submits 12
independent jobs (A through D for each of seeds 0, 1 and 2). Slurm decides
concurrency. Running it again submits a new grid. Leave the checkout unchanged
until all jobs finish.

Each job requests one A100, four CPUs, 64 GiB RAM and 24 hours on longq7-eng
with the default Slurm account. Override with `REVIEW_ACCOUNT`, `REVIEW_PARTITION`,
`REVIEW_GPU` or `REVIEW_TIME` on the make command line if needed. The wall time
limits each job's runtime. The job enables the compiled recent neighbor index
for training, validation and testing. Training uses CUDA, up to 50 epochs and
patience 5. Validation samples one intact batch per 20. Testing uses the full
728,919 events with separate user and product IDs and joint scoring.

The shared root defaults to `/mnt/beegfs/home/delgadoj2020/dyngrapheval-data`.
Set `HPC_DATA_DIR` on both machines to use another shared absolute path with
enough quota for the dataset, checkpoints and per-event outputs.

- `submissions/review-*/` contains submit.log, jobs.tsv and separate Slurm
  stdout and stderr files. Check jobs.tsv before retrying a partial submission.
- `runs/tgbl-review/<model>/seed<N>/<job-id>/` holds status, logs, checkpoint,
  sampling schedule, manifests, metrics.json, metrics.per_event.jsonl and
  a private MLflow database. Only COMPLETE indicates success. For abrupt
  kills, check Slurm accounting with `sacct -j JOB_ID`.
- Run `make review-mlflow` on the Mac with SSH access and the tracking server
  running. It copies only compact review-exports packets and imports training
  history, parameters and test metrics into dyngrapheval-review. Repeating
  the sync skips previously imported runs. The default server is
  `http://localhost:5050`. Compute jobs require no network connection to it.

#### Live Reviews metrics from your Mac

With MLflow running locally, run `make review-mlflow-live` in one Mac terminal
and authenticate to Athene there. Keep the HPC checkout at the submitted
revision until the queue drains. The watcher sends a small Python 3 reader
over SSH, reuses the SSH connection, and polls every 30 seconds (override
with `REVIEW_INTERVAL=60`). No inbound port or public MLflow URL is required.

The reader opens each job's SQLite database read-only. It returns parameters,
tags and metric histories, switching to the verified export after testing.
Look in `dyngrapheval-review` for the job's `slurm_id` and `phase` tags.
Runs appear when the trainer initializes MLflow. Metrics arrive at the
trainer's logging cadence, including peak GPU memory at training completion.
A hard kill can leave a stale phase, so check Slurm for authoritative status.

Ctrl-C stops the watcher. Restart it to catch up after sleep or disconnection.
Run only one importer at a time. The live and one-shot commands share the
source run ID and skip previously imported metric points.

### Reviews performance diagnostics

Use `make review-neighbors` on a machine with the v2 data in LOCAL_DATA.
It compares both hops of recent history for the positive endpoints in six
training batches, including the largest timestamp group. The timings cover
lookup only. Set `TGAT_RECENT_INDEX=1` to opt into the compiled implementation
for TGAT, or leave it unset for the original sampler.

On Athene, `make review-profile` submits one diagnostic A100 job. It uses
the existing CUDA environment and data, and runs A and B sequentially on
the same GPU, first with the original sampler and then with the compiled
one. It trains on a timestamp-complete prefix of about 10,000 events and
validates on the first validation day. Diagnostic runs skip testing and
do not publish study results. See HPC_DATA_DIR/benchmarks/profile-JOBID.out
and the individual run logs it names. Disable TGAT_PROFILE for production.
Profiling synchronizes CUDA between stages and adds overhead. Forward time
includes neighbor sampling, device transfers and loss computation.

Keep the submission checkout unchanged while old jobs are queued. Use a
separate git worktree for profiling and link its .venv to the existing
environment. The diagnostic does not release, replace or restart any jobs.

### Wiki robustness experiments

On the Mac holding the 12 original Wiki runs, run `make wiki-robustness`.
No HPC, MLflow, or training is needed. The inputs are the existing local
Wiki dataset, checkpoints, per-event evidence, and CPU score caches (including
`data/overnight-cpu`). Set `LOCAL_DATA` to relocate that tree. The target reads
SQLite in read-only mode and verifies cache identity, standard ranks, training
masks, paired schedules and chronological histories. It stops on missing inputs.
Progress appears by stage. Results go to `reports/wiki-robustness/full/index.html`
and the tables alongside it. Use `make wiki-robustness-smoke` for 100 diagnostic
events and 100 resamples in a separate smoke directory.

Individual targets are `wiki-statistics` (original paired contrasts),
`wiki-candidates` (lists, cache verification and baselines), `wiki-equal-size`,
`wiki-mixed`, and `wiki-robustness-report` (render existing full results).
The equal and mixed stages regenerate their own deterministic lists. Running
the complete target builds lists just once. Run one target at a time.

- Original scores use the original per-event ranks. For each online or frozen
  comparison, standard is restricted to exactly the same events. The primary
  contrast is the online minus standard change in (C−D)−(A−B) on first-time edits.
- Controlled tests re-rank subsets of each original full-list CPU score
  vector with the original tie rule. No model is rescored at a different batch
  size. The online reconstruction audit checks for differences against the
  independently evaluated historical lists. Official Wiki lists cover the
  historical pool and all previously observed unfamiliar alternatives.
- Equal-size compares K most recent distinct previously edited pages to
  K uniformly sampled official negatives, K = 1, 2, 4, 8, 16, 32. The additional
  prior_standard control restricts official negatives to previously observed
  pages. The headline contrast is recent minus sampled standard in C−A at K=4.
- Mixtures use K = 4, 8, 16, 32, with 0/25/50/75/100% familiar negatives.
  Take the most recent familiar pages and draw the remaining pages uniformly
  from previously observed pages the editor has never edited. The headline
  estimate is C−A with two familiar and two unfamiliar negatives. All five
  mixtures share the same events at a given K. Both controlled headline
  comparisons use first-time edits. These choices are exploratory.
- Sampling uses 20 fixed draws without replacement per event, nested by K
  within each pool. All models share the same lists. Exclude simultaneous
  positives. Average reciprocal ranks over draws, then average paired model
  effects over three seeds. Pointwise 95% percentile intervals use 10,000
  paired editor bootstrap samples conditional on fitted models and draws.
  The common cohort keeps the events supporting K=32 at every K. Inspect
  coverage before interpreting large K or narrow slices.
- In `candidates.npz`, the official matrix stores page IDs. Other candidate
  matrices store zero-based positions in that row, padded with −1. Draw seeds
  and event identifiers accompany them. The two event score archives contain
  model and baseline rows in settings.json order, with columns indexed by
  the corresponding kN_event arrays. Use primary.csv, statistics.csv, equal.csv,
  mixed.csv, replay_audit.csv and the coverage tables for analysis.

### Wiki familiarity diagnostics

After `make wiki-robustness`, run `make wiki-preference` to regenerate
`reports/wiki-robustness/full/preference.csv`. Uses the four-alternative
mixed cohort. Raw preference compares each of the last four distinct
eligible familiar pages against 20 draws of four unfamiliar pages, all
incorrect. Ties count half. Within each event, match each familiar page
to its nearest unfamiliar page in log global prior edit count and log
seconds since last global edit, with replacement. Each feature ratio must
be within 1.25 or 2 in either direction. Average supported comparisons
within event. Paired raw uses only familiar pages with a match.

Adjusted A subtracts one constant from every familiar score (including
a familiar target), per seed and held-out editor fold. The other four
folds set this constant to mimic C's pooled raw preference. This is
exploratory test-set cross-fitting, unsuitable for benchmark reporting.
MRR rows count familiar alternatives among four. Gap and pointwise
95% paired editor bootstrap limits describe C minus original A only.

## Research continuity

See the [Wikipedia findings](docs/WIKI_RESEARCH_FINDINGS.md) for results and limitations and the [dissertation research plan](docs/DISSERTATION_RESEARCH_PLAN.docx) for the five research phases.

After `make wiki-robustness`, run `make wiki-matched-ac` for the first-time candidate removal analysis and `make wiki-preference` for the familiarity diagnostics.
