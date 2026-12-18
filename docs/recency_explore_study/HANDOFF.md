# Cross-machine handoff

Branch: `feature/tgn-no-enc`

Baseline preservation commit: `989537b` (`Add reproducible temporal encoding and recency study workflow`)

## Current research state

Phase 1 literature/protocol review is complete. Historical-negative training is established prior work (ENS, CurNM, RP-NS). The proposed contribution is a controlled mechanism analysis, not a new sampler claim.

Phase 2 data-only support audit and existing seed-0 TGAT inactivity analysis are complete.

No historical/nonhistorical training sampler has been implemented yet. No new training jobs have been launched.

## Frozen primary grid

| Condition | Time output | One negative from |
|---|---|---|
| A | Learned TGAT | Source-nonhistorical pool |
| B | Zero output | Source-nonhistorical pool |
| C | Learned TGAT | Source-historical pool |
| D | Zero output | Source-historical pool |

Three seeds after smoke validation: 12 fresh runs.

Training uses the identical positive-event mask in all conditions: both pools must exist. Excluded positives remain in the full chronological graph history but contribute no direct loss. Validation and test remain unfiltered.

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

## Next implementation step

Implement the shared-mask TGAT training intervention only:

1. Build strict-prior destination availability and per-source histories without allowing equal-time leakage.
2. Construct disjoint historical and nonhistorical pools.
3. Preserve full canonical batches and full history; mask only the supervised loss.
4. Sample one negative per retained positive.
5. Use paired deterministic negative schedules across learned/zero variants for each family where feasible.
6. Record mask/policy hashes, exclusion counts, and effective retained counts in manifests.
7. Add behavioral tests before any GPU job.
8. Run one bounded smoke per condition, validate, then request approval for the 12-run matrix.

Do not add fallback, a 50/50 mixture, binning, or a fixed-encoder condition to the primary grid.

## New-machine setup

```bash
git clone git@github.com:importjose/DynGraphEval.git
cd DynGraphEval
git checkout feature/tgn-no-enc
uv sync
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
