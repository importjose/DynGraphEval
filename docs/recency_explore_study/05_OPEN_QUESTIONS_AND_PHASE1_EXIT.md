# Open questions and Phase 1 exit criteria

## Literature questions resolved in Phase 1

1. **Source-specific historical-negative training:** yes. CurNM constructs source-specific historical-neighbor pools; ENS and RP-NS establish other temporally hard training strategies.
2. **Matched historical versus nonhistorical extremes:** not identified in the screened close work. CurNM and ENS use mixtures/curricula rather than our one-negative, shared-mask factorial contrast.
3. **Explicit time-output interaction:** not identified in the screened close work. Temporal information is used in negative selection, but the reviewed studies do not isolate learned versus zero time output under the two negative families.
4. **Strict first-time pair versus Return interaction:** not identified in the reviewed close methods. Inductive-node evaluation is not the same definition.
5. **Source inactivity as outcome moderator:** temporal proximity is used by ENS/CurNM and repeat models, but the same prespecified inactivity-stratified time-ablation analysis was not identified.
6. **Adjacent repeat/explore literature:** repeat-aware recommendation explicitly models time intervals and exploration/exploitation, supporting the behavioral distinction, but it is not the same temporal-GNN experiment.

“Not identified” is intentionally narrower than “never published.” See the structured-search limitations.

## Open protocol questions

1. What fraction of training events has both proposed pools?
2. How many strict first-time Explore events remain represented after loss filtering?
3. Are any inactivity categories too sparse by event or distinct-source count?
4. How often does the legacy random sampler:
   - collide with a current positive;
   - select another same-time positive;
   - select a historical destination;
   - select a destination before its first observed training appearance?
5. Does loss masking create batches with zero retained examples?
6. What exact validation metric currently selects checkpoints, and should it remain unchanged?
7. Can learned and zero-time conditions share exact sampled negative schedules without coupling unrelated model randomness?
8. Does the current zero-output intervention cover every intended TGAT time path while preserving architecture shape and initialization parity?

## Open analysis questions

1. Should strict first-time novelty include earlier validation/test interactions under the online stream? Current proposal: yes, any strictly earlier interaction.
2. Should no-source-history events remain a descriptive group even though Recency MRR excludes them? Current proposal: yes; report Standard performance and exclusion counts.
3. Should Hits@K be reported when candidate sets are frequently smaller than K? Current proposal: only with denominator/context and candidate-count stratification.
4. What practical Return and Standard degradation tolerance should be agreed before training? Provisional plan value: 0.01 absolute MRR, not a formal noninferiority margin.
5. What independent dataset or held-out stream can provide confirmation after the exploratory tgbl-wiki study?

## Phase 1 completion and transition criteria

Phase 1 research tasks are complete when the documentation/review items are checked. Transition to Phase 2 additionally requires the final approval item:

- [x] Dedicated durable study-record directory exists.
- [x] Research question and scope are recorded.
- [x] Original TGAT, TGN, and GraphMixer training code has been checked at recorded commits.
- [x] Initial relevant paper metadata and findings are recorded.
- [x] Current repository training/evaluation behavior is audited from code and actual run logs.
- [x] Candidate contribution and prohibited overclaims are recorded.
- [x] Design decisions are logged.
- [x] Broader structured literature search is completed and screened.
- [x] Accessible close prior work is reviewed and entered into the comparison table; paper metadata, available full text, and author code are used transparently.
- [x] Exact benchmark/training terminology is reconciled across the closest papers.
- [x] Phase 1 findings receive a final consistency review.
- [x] User approves transition to Phase 2 data-only implementation (2026-12-17).

## Phase 2 entry condition

Do not implement the training sampler or launch jobs first. Phase 2 begins with a data-only chronological audit that estimates pool sizes, shared-mask retention, inactivity support, and legacy sampler collisions. If support is inadequate, return to the design decision rather than silently introducing fallback or changing categories.
