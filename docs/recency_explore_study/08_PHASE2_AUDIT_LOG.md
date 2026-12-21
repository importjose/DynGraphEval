# Phase 2 data-only audit log

## Status

The real tgbl-wiki audit completed locally on 2026-12-17. Artifacts are stored under `evidence/recency_explore_audit/tgbl-wiki/`. No model training was performed.

## Implemented artifacts

- `scripts/analyze_recency_inactivity.py`
- `tests/test_recency_inactivity.py`
- `hpc/slurm/analyze_recency_inactivity.sh`
- Make targets `hpc-recency-audit` and `hpc-fetch-recency-audit`

## Audit outputs

The audit writes:

- `event_annotations.jsonl`: one row per original event, preserving row identity;
- `summary.json`: support, retention, canonical-batch, and legacy-sampler expected-risk summaries.

Remote output location:

`$DATA_DIR/recency_explore_audit/<dataset>/`

Local fetched location:

`evidence/recency_explore_audit/<dataset>/`

## Definitions implemented

- strict-past history (`timestamp < query timestamp`);
- equal-time groups annotated before group update;
- source inactivity based on prior outgoing source events;
- strict online Return/Explore pair label;
- globally strict-prior destination universe;
- per-source historical and nonhistorical pools;
- exclusion of every same-source positive at the current timestamp;
- shared loss eligibility when both pools are nonempty;
- canonical full-stream timestamp batch support without repacking retained events.

## Legacy sampler audit

Exact per-event probabilities are computed under a uniform draw from the full training destination universe for:

- drawing the event's own positive destination;
- drawing any same-source/same-time positive;
- drawing a noncurrent historical destination;
- drawing a destination not yet observed by that event time.

These categories can overlap and are reported as expected counts, not a reconstruction of the nondeterministic legacy draws.

## Local validation

`python3 -m unittest tests.test_recency_inactivity -v`

Result: 5 tests passed.

`python3 -m unittest tests.test_recency_inactivity tests.test_recency_protocol tests.test_timestamp_grouping -v`

Result: 16 tests passed.

Tests cover gap boundaries, unsorted/invalid inputs, split-local indices, history across splits, same-time non-observation, pool sizes, shared mask behavior, and canonical batch packing.

## Execution commands

```bash
make hpc-push \
  HPC_SSH_OPTS="-o PubkeyAuthentication=no -o PreferredAuthentications=keyboard-interactive,password"

make hpc-recency-audit \
  HPC_SSH_OPTS="-o PubkeyAuthentication=no -o PreferredAuthentications=keyboard-interactive,password"

# After completion:
make hpc-fetch-recency-audit \
  HPC_SSH_OPTS="-o PubkeyAuthentication=no -o PreferredAuthentications=keyboard-interactive,password"
```

## Real-data findings

### Artifact integrity

- 157,474 event rows: 110,232 train, 23,621 validation, 23,621 test.
- Event annotation SHA-256: `5b310f9c2299b999af3eb4dba51abf5cdaebbea47e3d730a3dd174fe09819861`.
- Stored event count and recomputed line count match; recomputed hash matches.

### Shared loss-mask retention

| Population | Total | Eligible | Retained |
|---|---:|---:|---:|
| All training events | 110,232 | 55,992 | 50.79% |
| Strict Explore | 13,545 | 7,021 | 51.83% |
| Strict Return | 96,687 | 48,971 | 50.65% |
| Training sources | 6,523 | 1,935 represented | 29.66% |

Ineligibility is almost entirely caused by an empty historical pool: 54,239 events. One event has both pools empty. No event has only the nonhistorical pool empty. The historical requirement—not availability of unfamiliar destinations—is the selection bottleneck.

### Retention by source inactivity

| Source inactivity | Total training events | Eligible | Retained |
|---|---:|---:|---:|
| Under 1 hour | 79,477 | 40,656 | 51.15% |
| 1 hour–1 day | 16,915 | 10,638 | 62.89% |
| 1 day–1 week | 6,542 | 4,181 | 63.91% |
| 1 week or more | 774 | 517 | 66.80% |
| No source history | 6,524 | 0 | 0% |

Every canonical training batch retains loss events: 552 batches, minimum 11, median 107, maximum 166 eligible events. No stream repacking or empty-loss batch policy is needed for tgbl-wiki under the current definitions.

### Eligible cell support

| Cell | Events | Distinct sources |
|---|---:|---:|
| Under 1 hour / Explore | 2,158 | 674 |
| Under 1 hour / Return | 38,498 | 1,263 |
| 1 hour–1 day / Explore | 2,332 | 872 |
| 1 hour–1 day / Return | 8,306 | 920 |
| 1 day–1 week / Explore | 2,081 | 1,149 |
| 1 day–1 week / Return | 2,100 | 848 |
| 1 week+ / Explore | 450 | 440 |
| 1 week+ / Return | 67 | 67 |

The week-plus Return cell is below the prespecified 100-event descriptive threshold and must be marked sparse. The primary Explore cells remain usable, including 450 week-plus events.

Historical pools are small: among eligible Explore events their median size is 3 (p25 1, p75 10). Nonhistorical pools are large: median 801. Sampling remains one uniform negative from the selected family, so negative quantity is matched even though pool diversity differs by design.

### Legacy unrestricted-random expected risks

The full training destination universe contains 952 destinations. Expected counts across 110,232 uniform legacy draws are:

| Risk category | Expected draws | Fraction |
|---|---:|---:|
| Event's positive destination | 115.79 | 0.105% |
| Any same-source/same-time positive | 115.80 | 0.105% |
| Historical, noncurrent destination | 500.56 | 0.454% |
| Destination not yet observed by event time | 20,925.53 | 18.98% |

Categories may overlap. These are exact expected values under the sampler distribution, not reconstructed random draws. The largest mismatch is destination availability: almost one in five expected legacy negatives comes from a destination not yet observed at that training time.

## Phase 2 gate assessment

The proposed shared-mask experiment is feasible on tgbl-wiki:

- 55,992 retained training events;
- 7,021 strict Explore training events;
- 1,935 represented sources;
- no empty-loss canonical batches;
- adequate primary inactivity/Explore support.

Required caveats:

- conclusions apply to a filtered, historically active training population;
- no-source-history events receive no direct training loss but remain in history and full evaluation;
- the week-plus Return training cell is sparse;
- all four final conditions require fresh runs because legacy random training is neither strict-prior nor guaranteed nonhistorical.

The next step is to review and freeze these findings before implementing the training sampler. Do not add fallback or remove excluded events from graph history.
