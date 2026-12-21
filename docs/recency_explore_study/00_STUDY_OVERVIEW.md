# Study overview

## Plain-language question

When a source makes a new connection, does the time since its last activity affect how useful explicit time features are? If the model trains against familiar alternatives instead of unfamiliar ones, does it learn to use those time features differently?

## Formal question

**How does source inactivity moderate the benefit of explicit elapsed-time features for strict first-time temporal links, and how is that benefit changed by training against historical rather than nonhistorical destination negatives on a shared eligible event population?**

## Why this question arose

Existing seed-0 Online Recency results show that original TGAT outperforms zero-time TGAT in both pre-test strata:

| Stratum | Original TGAT | Zero-time TGAT | Difference |
|---|---:|---:|---:|
| Return | 0.7991 | 0.6978 | +0.1013 |
| Explore | 0.6974 | 0.5774 | +0.1200 |

Evidence:
- `runs/tgbl-wiki/tgat/seed0/4956263/metrics.json`
- `runs/tgbl-wiki/tgat_no_enc/seed0/4956266/metrics.json`

This is motivation, not confirmation:
- it is one seed;
- the current label is pre-test novelty, not strict online first occurrence;
- the evaluation is conditional on Recency eligibility;
- the true positive is supplied for ranking;
- zero time output removes explicit time features but leaves chronological history and temporal neighborhood construction.

## Proposed causal factors

A 2 x 2 training design:

| | Nonhistorical negative | Historical negative |
|---|---|---|
| Learned time encoder | A | C |
| Zero time output | B | D |

Every retained positive receives one negative. A positive is retained for loss only if both disjoint pools exist. All events remain in the chronological historical stream.

## Primary contrasts

1. `C - A`: does historical-negative training improve the original model on strict first-time Explore events?
2. `(C - D) - (A - B)`: does historical-negative training change the measured benefit of explicit time features?

These are distinct questions. Historical training can improve both time conditions equally, which would support a training benefit but not a time-feature interaction.

## Source inactivity categories

Analysis labels only; model input remains continuous:

- under 1 hour;
- 1 hour to under 1 day;
- 1 day to under 1 week;
- 1 week or more;
- no strict-prior source history.

The final boundaries must be frozen using training/validation support, not test performance.

## Phases

1. Literature and protocol positioning.
2. Data-only strict-history annotation and shared-mask retention audit.
3. Existing-checkpoint inactivity analysis.
4. Controlled 12-run TGAT experiment, only after approval.
5. Consolidated analysis and bounded claims.
6. Optional architecture or dataset replication.

## What this study does not claim

- It does not invent historical negative sampling.
- It does not show semantic understanding of time.
- It does not evaluate open-world retrieval of unseen destinations.
- It does not remove all temporal signals in the zero-time condition.
- It is not an exact reproduction of the original architecture papers.
