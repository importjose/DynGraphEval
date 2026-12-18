# DynGraphEval

Research code for auditing elapsed-time encoding in temporal graph link-prediction models on [TGB](https://tgb.complexdatalab.com/).

> **Research status:** Phase 1 correctness and provenance work is active. Existing tgbl-wiki numbers are exploratory, not confirmatory. See [`docs/PHASE1_AUDIT.md`](docs/PHASE1_AUDIT.md) before interpreting results.

## Questions

- Does explicit elapsed time improve prediction beyond temporal neighbor selection and memory?
- Do learned time-encoder parameters help?
- How much temporal precision is useful?
- Do TGN, TGAT, and GraphMixer consume time differently?

The evaluator reports Standard MRR, Recency MRR, pre-test Return/Explore strata, and capped-K recency curves. These metrics currently use different candidate and eligibility populations; the protocol limitations are documented in the Phase 1 audit.

## Supported workflow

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
