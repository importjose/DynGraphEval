# Cross-machine handoff

Branch: `feature/tgat-shared-mask`

Baseline preservation commit: `989537b` (`Add reproducible temporal encoding and recency study workflow`)

## Current research state

Phase 1 literature/protocol review is complete. Historical-negative training is established prior work (ENS, CurNM, RP-NS). The proposed contribution is a controlled mechanism analysis, not a new sampler claim.

Phase 2 data-only support audit and existing seed-0 TGAT inactivity analysis are complete.

Both TGAT trainers now support the controlled sampler. Local synthetic tests cover the masks, negative draws, trainer helpers and submission logic. The full local data check and CPU gradient tests passed. Four GPU smoke runs remain pending.

## Frozen primary grid

| Condition | Time output | One negative from |
|---|---|---|
| A | Learned TGAT | Source-nonhistorical pool |
| B | Zero output | Source-nonhistorical pool |
| C | Learned TGAT | Source-historical pool |
| D | Zero output | Source-historical pool |

Three seeds after smoke validation: 12 fresh runs.

Training uses the identical positive-event mask in all conditions: both pools must exist. Excluded positives remain in the full chronological graph history but contribute no direct loss. The training eligibility mask never applies to validation or test.

## Key support findings

- 55,992 / 110,232 training events retained (50.79%).
- 7,021 strict Explore training events retained.
- 1,935 / 6,523 sources represented by eligible loss events.
- No canonical training batch has zero eligible events.
- Historical pools are the bottleneck; eligible Explore median historical pool size is 3.
- Legacy unrestricted-random sampling has an estimated 18.98% chance of drawing a destination not yet observed at the event time.

Evidence:
- `evidence/recency_explore_audit/tgbl-wiki/summary.json`
- `docs/recency_explore_study/08_PHASE2_AUDIT_LOG.md`

The large reproducible `event_annotations.jsonl` is intentionally not versioned. Regenerate it with `scripts/analyze_recency_inactivity.py`.

## Critical strict-novelty correction

The old pre-test Explore label mixed true first-time pairs with pairs that first appeared earlier during test. Under strict online novelty, original TGAT versus zero-time TGAT has:

- strict Explore Online Recency MRR: 0.3754 versus 0.3551 (`+0.0203`);
- strict Return Online Recency MRR: 0.8161 versus 0.6991 (`+0.1170`).

By strict Explore source inactivity, original-minus-zero MRR is:

- under 1 hour: `-0.0038` (413 eligible);
- 1 hour–1 day: `+0.0334` (414);
- 1 day–1 week: `+0.0178` (492);
- 1 week+: `+0.0382` (325).

These are exploratory seed-0 results. Candidate-set size falls with inactivity, so raw MRR across gap categories is not directly causal. The paired model difference uses identical candidates.

Evidence:
- `evidence/recency_explore_audit/tgbl-wiki/existing_tgat_scores/REPORT.md`
- `evidence/recency_explore_audit/tgbl-wiki/existing_tgat_scores/summary.json`

## Training protocol

The shared-mask TGAT intervention follows these rules.

1. Build strict-prior destination availability and per-source histories without allowing equal-time leakage.
2. Construct disjoint historical and nonhistorical pools.
3. Preserve full canonical batches and full history; mask only the supervised loss.
4. Sample one negative per retained positive.
5. Use paired deterministic negative schedules across learned/zero variants for each family where feasible.
6. Record mask/policy hashes, exclusion counts, and effective retained counts in manifests.
7. Add behavioral tests before any GPU job.
8. Run one bounded smoke per condition, validate, then request approval for the 12-run matrix.

Do not add fallback, a 50/50 mixture, binning, or a fixed-encoder condition to the primary grid.

## Next step on Athene

From the reviewed local checkout, deploy with `make hpc-push`, run `make hpc-setup` and `make hpc-prefetch` for a fresh deployment, then run
`make hpc-tgat-study-smoke` against the configured Athene environment.
The launcher checks dependencies, runs CPU tests and compares both full
training masks row by row with the Phase 2 audit. A failed check stops submission.
To run only the data check on Athene, use
`.venv/bin/python scripts/check_tgat_study.py --datasets-dir "$DATA_DIR/datasets"`.

Jobs run in A, B, C, D submission order with seed 0 and one epoch. Requested
prefixes are 5,000 train, 1,000 validation and 500 test events, adjusted to
complete timestamps. These runs check execution only. Review each run log,
checkpoint, metrics and per-event output. On Athene run
`.venv/bin/python scripts/check_tgat_study.py --manifests A/manifest.json B/manifest.json C/manifest.json D/manifest.json`
with the four actual paths under `$DATA_DIR/runs/tgbl-wiki/<model>/seed0/<job-id>/`.
The checker compares stream, mask, updates, evaluation configuration, source,
dataset and paired negative schedules. Get approval before the 12 full runs.

Preview all cells offline with `make hpc-study-plan`. After reviewing the smoke
runs and obtaining approval, use `make hpc-study-full SMOKE_IDS="101 102 103 104"`
with the actual numeric A, B, C and D job IDs. The launcher checks source
identity, artifact hashes and smoke limits before submission. It requests
50 epochs per run (the existing trainer default), seeds 0, 1 and 2, and full
evaluation. Check the smoke timing against the 5h45 Slurm limit first.

The controlled launcher sets `TGAT_NEGATIVE_POLICY` to `nonhistorical` (recorded
as `nonhistorical_random`) or `historical`. Leaving it unset preserves baseline
sampling. Draws are regenerated deterministically each epoch. Controlled runs
use a fixed epoch budget and select the highest event-weighted Standard
validation MRR every five epochs and at the final epoch. The cluster defaults to full validation. For each full pass,
`validation_comparison.jsonl` records the full and sampled MRR at that checkpoint.
Compare checkpoint order and best epochs before adopting sampled validation for
the primary matrix. Set `STUDY_VALIDATION=stratified5` on the plan and submission
targets to apply it uniformly to the 12 jobs. Local full training defaults to
this faster protocol. The sample uses an independent seed 0 to select one intact
batch per consecutive block of 20 canonical batches, including the last partial
block. Original indices, all neighbor history, validation candidates and the
full final test are preserved. Only deterministic recent-neighbor TGAT validation
reuses query source embeddings. Each job stores `sampling.json` beside the
checkpoint and embeds it in both training and evaluation manifests.

## New-machine setup

```bash
git clone git@github.com:importjose/DynGraphEval.git
cd DynGraphEval
git checkout feature/tgat-shared-mask
make setup
```

Regenerate the local audit if needed:

```bash
mkdir -p data/datasets evidence/recency_explore_audit/tgbl-wiki
uv run python scripts/analyze_recency_inactivity.py \
  --dataset tgbl-wiki \
  --datasets-dir data/datasets \
  --output-dir evidence/recency_explore_audit/tgbl-wiki
```

Canonical plan and records:
- `docs/RECENCY_EXPLORE_RESEARCH_PLAN.md`
- `docs/recency_explore_study/README.md`
- `docs/recency_explore_study/07_PHASE1_SYNTHESIS.md`
- `docs/recency_explore_study/08_PHASE2_AUDIT_LOG.md`
