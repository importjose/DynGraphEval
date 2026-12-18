# Recency–Explore Study Record

This directory is the durable research record for the proposed study of source inactivity, explicit elapsed-time features, negative-sampling strategy, and first-time temporal connections.

## Ground rules

1. Record observations separately from interpretations and decisions.
2. Cite local evidence by path and external evidence by stable URL, version, and access date.
3. Preserve contrary and null evidence; do not rewrite the research history after seeing results.
4. Label exploratory analyses, confirmatory tests, and implementation checks explicitly.
5. Do not claim that historical negatives are novel.
6. Do not equate a zero-output time encoder with removal of all temporal information.
7. Do not launch jobs, commit, publish, or release from this record without separate authorization.

## Current scope

- Architecture: TGAT first.
- Dataset: `tgbl-wiki` first.
- Time conditions: learned continuous encoder and zero-output encoder.
- Negative conditions: one nonhistorical negative or one historical negative.
- Training population: a shared mask where both negative pools exist.
- Seeds: 0, 1, 2; 12 fresh runs if later approved.
- No binning and no special fixed-encoder condition.

## Contents

- [`00_STUDY_OVERVIEW.md`](00_STUDY_OVERVIEW.md): question, motivation, and phase map.
- [`01_LITERATURE_AND_PRIOR_ART.md`](01_LITERATURE_AND_PRIOR_ART.md): paper and original-code findings.
- [`02_CURRENT_PROTOCOL_AUDIT.md`](02_CURRENT_PROTOCOL_AUDIT.md): what this repository currently trains and evaluates.
- [`03_NOVELTY_AND_CLAIM_BOUNDARIES.md`](03_NOVELTY_AND_CLAIM_BOUNDARIES.md): supported positioning and prohibited overclaims.
- [`04_DECISION_LOG.md`](04_DECISION_LOG.md): chronological design decisions and reasons.
- [`05_OPEN_QUESTIONS_AND_PHASE1_EXIT.md`](05_OPEN_QUESTIONS_AND_PHASE1_EXIT.md): unresolved issues and exit criteria.
- [`06_STRUCTURED_LITERATURE_SEARCH.md`](06_STRUCTURED_LITERATURE_SEARCH.md): queries, screening, and closest prior work.
- [`07_PHASE1_SYNTHESIS.md`](07_PHASE1_SYNTHESIS.md): completed Phase 1 conclusions and Phase 2 handoff.
- [`08_PHASE2_AUDIT_LOG.md`](08_PHASE2_AUDIT_LOG.md): data-only implementation, validation, and execution record.
- [`sources/README.md`](sources/README.md): source manifest and verification notes.
- [`../RECENCY_EXPLORE_RESEARCH_PLAN.md`](../RECENCY_EXPLORE_RESEARCH_PLAN.md): full implementation and analysis plan.

## Record status

Phase 1 is complete for study-design purposes. Phase 2 data-only audit implementation is locally complete and tested; execution on the real tgbl-wiki dataset is pending on Athene. No model-training intervention has been implemented or launched.

Last updated: 2026-12-17 UTC.
