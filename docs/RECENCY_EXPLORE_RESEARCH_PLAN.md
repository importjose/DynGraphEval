# Research plan: inactivity, temporal features, and new connections

Status: proposed; planning only. No new training or evaluation jobs authorized by this document.

## 1. Research question

**How does source inactivity affect the benefit of explicit elapsed-time features when predicting first-time connections, and does training against historical alternatives change that benefit?**

Plain language: when someone has been inactive for an hour versus a week, does knowing the timing help predict their next new connection? Can more realistic wrong answers during training improve that ability?

### Scope

- Start with TGAT on tgbl-wiki: original learned continuous encoder versus zero time-encoder output.
- Do not resume time-binning experiments or include a fixed-encoder variant.
- Gap categories are analysis labels only. Do not round or transform model timestamps.
- Keep architecture, chronological history, feature availability, optimizer, stopping rule, and training compute matched across conditions.
- Use TGN later as a memory-based replication if the initial study is informative and resources permit. GraphMixer is optional, with an explicit decision because its native time encoder is fixed.
- Historical artifacts remain preserved. Do not delete, relabel, or overwrite existing results silently.
- Do not claim exact reproduction of the original papers: these are TPNet-based implementations adapted to TGB and the repository's causal batching protocol.

## 2. Motivation and evidence

Existing seed-0 TGAT Online Recency results:

| Pre-test stratum | Original TGAT MRR | Zero-time TGAT MRR | Difference |
|---|---:|---:|---:|
| Return | 0.7991 | 0.6978 | +0.1013 |
| Explore | 0.6974 | 0.5774 | +0.1200 |

Sources:
- `runs/tgbl-wiki/tgat/seed0/4956263/`
- `runs/tgbl-wiki/tgat_no_enc/seed0/4956266/`

These results motivate, but do not confirm, the hypothesis. They are one seed, use pre-test pair labels rather than strict first-time labels, and include only Recency-eligible positives.

Important interpretation limits:
- High Recency MRR alone is not evidence that the model uses elapsed time.
- The current cap of 999 exceeds all observed candidate counts in the inspected online runs (maximum 453). At this cap the evaluator includes all eligible historical destinations, not just a short recent window.
- The median online candidate count is four negatives. Hits@10 can therefore be trivially perfect for many queries.
- The true positive is explicitly included for ranking. This is not open-world candidate retrieval.
- Zero time output removes explicit time features, not chronological history selection, event ordering, or all temporal information.
- Existing test results have already been inspected. Further analyses on this dataset must be described as exploratory; multiple seeds do not restore an untouched test set.

## 3. Hypotheses

H1: The advantage of explicit elapsed-time features differs across source-inactivity regimes.

H2: On a common eligible training population, sampling historical rather than nonhistorical negatives improves Online Recency MRR on strict first-time connections.

H3: The time-feature advantage changes under historical-negative training, indicating an interaction between the training task and access to elapsed-time features.

H4: Improvements can be obtained without unacceptable degradation in Return or Standard performance.

These hypotheses are separate. H2 can hold without H3. No hypothesis assumes long inactivity is harder or that historical negatives force temporal reasoning.

## 4. Precise event definitions

For query event `(u, v, t)`, let `H(<t)` contain only interactions strictly before t, including earlier evaluation groups under online history.

### Source inactivity (primary grouping variable)

`gap_source = t - max{s : (u, w, s) is in H(<t)}`.

Use source-role outgoing history, matching the candidate generator. If no such interaction exists, label `no_source_history`; do not substitute time since dataset origin.

### Pair inactivity (secondary diagnostic)

`gap_pair = t - max{s : (u, v, s) is in H(<t)}`.

For pairs with no history, label `never_seen`; do not invent a numeric gap.

### Strict online novelty (primary strata)

- Return: `(u, v)` occurred strictly before t.
- First-time Explore: `(u, v)` never occurred strictly before t.
- Every event at the same timestamp is classified before any event in that group is added to history. Repeated same-time rows cannot see one another.

### Legacy pre-test novelty (secondary, backward-compatible)

Retain `pretest_stratum` separately. A pre-test Explore pair can become Return later in testing. Report the cross-tabulation; never overwrite or reinterpret historical labels.

### Additional descriptive fields

Source prior-event count, unique historical destinations, destination prior activity, candidate count, split, timestamp, frozen/online eligibility and reason, and cold-start status using strictly prior data. Node-first-seen status and pair novelty must not be conflated.

## 5. Phase A: establish protocol and literature positioning

1. Review original TGAT/TGN/GraphMixer training code and papers, temporal negative-sampling work, and Return/Explore or repeat/novel-link research.
2. Position against direct training-negative prior work: Gao et al.'s ENS (2024), Chen et al.'s CurNM (2025), and Bogacki et al.'s RP-NS (2023), plus Poursafaei et al.'s historical-negative evaluation (2022) and TGB (2023).
3. Build a literature table: negative construction, training versus evaluation, negative count, time-feature ablation, first-time-pair definition, inactivity analysis, datasets, and principal findings.
4. Record exact implementation/source versions and actual run configurations.
5. Verify baseline hashes, event identity, complete counts, training protocol, masks, candidate-cache identity, and provenance. Do not assume filenames alone establish comparability.
6. Audit sampled-positive collisions and same-time positive exclusion in the existing random training sampler. Quantify the historical issue; never silently rewrite old results.

Deliverable: a literature/protocol comparison and a bounded novelty claim. Historical-negative training, source-specific historical-neighbor pools, and temporally hard negative curricula are established prior work. The proposed contribution is a simple matched mechanism analysis of negative familiarity x explicit-time output x strict novelty x source inactivity.

## 6. Phase B: data-only inactivity annotation

Create a CPU-only chronological pass over the original dataset:

1. Load and validate dataset identity, timestamp units, chronological ordering, and split masks.
2. For each timestamp group, compute annotations from the current strict-past history.
3. After all annotations in that group, update the histories.
4. Save one row per event with stable dataset-row identity. Retain duplicate events separately.
5. Join evaluation records by verified row identity plus source/destination/time checks; event indices must be checked for split-local versus global meaning.
6. Validate one-to-one joins and fail on missing or duplicate matches.

### Primary gap categories

- Under 1 hour: `0 < gap < 3600` seconds.
- 1 hour to under 1 day: `3600 <= gap < 86400`.
- 1 day to under 1 week: `86400 <= gap < 604800`.
- 1 week or more: `gap >= 604800`.
- No source history: separate nonnumeric category.

Zero gaps should not occur with strict-earlier history; treat unexpected zero/negative gaps as errors.

Inspect support using training and validation only before finalizing categories. Suggested sparse-cell flag: fewer than 100 eligible events or 30 distinct sources. Sparse cells remain visible but are descriptive; do not merge categories based on test performance. Use a training-defined quantile grouping as a prespecified sensitivity analysis if needed.

Also compute the shared training-loss eligibility mask defined in Phase D. Report both pool sizes and exclusion reasons by source inactivity, strict novelty, source activity, and split. Hash the mask and its defining policy. This is separate from Recency evaluation eligibility.

Deliverables: versioned event annotation artifact, data provenance, counts by split/gap/novelty/eligibility, distributions of source activity and candidate counts, and a training-retention report. Check that retained first-time Explore events have sufficient support before approving training.

## 7. Phase C: analyze existing models without retraining

Analyze original and zero-time TGAT checkpoints on identical candidates and eligible events.

For each gap category x novelty stratum report:
- total events and distinct sources;
- eligible events, eligibility fraction, exclusion reasons;
- candidate-count median, quartiles, and range;
- Online Recency MRR and time-feature difference;
- Hits@1 as a secondary metric;
- Standard MRR, both native and restricted to the same Recency-positive mask where available;
- Frozen Recency as a secondary sensitivity check.

Avoid interpreting high Hits@10 as retrieval success. If reported, show the fraction of queries having ten or fewer total candidates and performance on larger sets separately. Native tie handling must be preserved.

Compare within candidate-count and source-activity strata to assess composition effects. Such conditioning is a diagnostic, not a proof of causal inactivity effects.

Figures:
1. Counts and eligibility across source gaps.
2. Original versus zero-time MRR by gap, with separate Return/Explore panels.
3. Time-feature benefit by gap.
4. Candidate-count and activity distributions by gap.

Do not select a winning test category and then call its follow-up confirmatory. Freeze all proposed follow-up analyses using validation evidence before new final evaluations.

## 8. Phase D: controlled training experiment

### Primary 2 x 2 design

| Condition | Explicit time features | Negative sampler |
|---|---|---|
| A | Original learned TGAT encoder | Nonhistorical random |
| B | Zero encoder output | Nonhistorical random |
| C | Original learned TGAT encoder | Historical |
| D | Zero encoder output | Historical |

Use seeds 0, 1, and 2: 12 fresh training runs. Mixtures, all-history losses, and extra-negative-count experiments are outside this initial matrix. Historical means sampling one negative, not scoring every historical destination.

### Two disjoint pools

For a source u at timestamp t, define:
- `V(<t)`: destination IDs observed in the destination role anywhere in the training stream strictly before t. Use this common, causally available universe for both samplers; do not discover IDs from later training, validation, or test events.
- `D_u(<t)`: unique destinations visited by u strictly before t.
- `P_u(t)`: all observed true destinations for u at the current timestamp, including positives in other rows of that timestamp group. Use this only to prevent false-negative labels, never as model input.

Historical pool: `N_hist = (V(<t) intersect D_u(<t)) minus P_u(t)`.

Nonhistorical pool: `N_new = V(<t) minus (D_u(<t) union P_u(t))`.

The pools must be disjoint. Draw uniformly over unique destination IDs in the selected pool. Nonhistorical means new to the source, not new globally. Do not frequency- or recency-weight either pool. Do not use future positives to exclude negatives.

### Common training-loss eligibility

An event contributes to the loss only when both `N_hist` and `N_new` are nonempty. Precompute one deterministic, versioned mask and apply it to all four conditions and all seeds. No random fallback is permitted.

Record counts for historical-pool empty, nonhistorical-pool empty, and both empty, plus retained fractions by gap/novelty/activity and distinct sources. First-ever source interactions will be excluded from the loss. This restricts the supervised population and must be acknowledged in conclusions.

### Preserve the full historical stream

Filtering means masking the loss, not removing events from the dataset or graph. Excluded positive events still enter strict-past histories after their timestamp group, remain available to neighborhood lookup, and establish source/pair activity and pool membership. Build canonical batches from the full stream before applying the loss mask; never repack retained events into new batches.

For TGAT, preserve the full chronological neighbor history. For a later stateful-model replication, excluded positives must still follow the same causal state-update schedule; skipping their direct loss must not skip memory updates. State-update gradients and detachment must be explicitly specified for that replication.

### Match negative quantity and updates

Use exactly one negative per retained positive in every condition. Average the loss over retained examples, not the original unmasked batch size. For a batch with no retained examples, skip optimizer and optimizer-step scheduler updates consistently while preserving history processing. Keep retained positive identities, batches, and update counts matched across conditions.

Use explicit labels `nonhistorical_random` and `historical` in manifests. A/B are not the old unrestricted-random baseline.

### Training controls

- Same architecture, raw features, batch packing, neighborhood selection, positive stream, loss normalization, optimizer, epoch budget, and validation schedule.
- Preserve pointwise binary cross-entropy.
- Fixed seed schedule and isolated RNGs for model initialization and negative sampling.
- Pair negative schedules across original/zero-time variants for a given sampler where feasible.
- Use the same prespecified checkpoint-selection rule, preferably the current Standard-validation MRR rule for continuity; verify and document the implementation before launching. Do not switch the criterion for the historical conditions.
- Select no hyperparameters using test results.
- TGN, if later added, needs full warmup/state isolation and all intended time-encoder paths covered by the ablation.

### Baseline reuse decision

Existing runs support Phase C exploratory analysis only. All four controlled conditions require fresh training because shared loss filtering, the strict-prior destination universe, positive-collision exclusions, and the nonhistorical restriction differ from the old baseline. Do not attribute differences from legacy runs solely to negative family; the primary causal comparisons are within the new matched matrix.

### Evaluation population stays unchanged

Do not apply the training-loss mask to validation or test metrics. Evaluate the full original splits under the existing Standard/Frozen/Online protocols and report their native eligibility. Keep candidate caches and positive masks identical across compared models. Optional matched-support subgroups are supplemental and must not replace full-population reporting. No-source-history queries remain visible in counts and Standard evaluation even when Recency cannot score them.

## 9. Outcomes and interpretation

### Primary efficacy contrast

On strict first-time Explore events eligible for Online Recency:

`C - A`.

This asks whether the treatment improves the original model.

### Primary mechanism contrast

On the same events/candidates:

`(C - D) - (A - B)`.

This asks whether the performance advantage of explicit time features increases under historical-negative training. Compute per-seed, then summarize paired seed results.

### Secondary outcomes

- Above contrasts by prespecified source-inactivity category.
- Online Return MRR and Hits@1.
- Standard MRR.
- Frozen Recency and legacy pre-test novelty strata.
- Inactivity interactions, with counts and candidate-count controls.

### Guardrails

Before training, agree on a practical degradation tolerance for Return and Standard MRR. A provisional tolerance is 0.01 absolute MRR, subject to validation-based review and explicit approval. Falling within the tolerance in a mean estimate is not a formal noninferiority result without adequate uncertainty support.

### Possible outcomes

- C improves and the mechanism contrast is positive: supports the proposed temporal-feature interaction.
- C and D improve similarly: useful training improvement, but little evidence of increased dependence on elapsed-time features.
- Only Return improves: historical training may favor familiarity rather than exploration.
- Explore improves while Return degrades: report a trade-off.
- No improvement: meaningful negative result under this sampler and dataset; do not keep adding conditions until a positive result appears.

## 10. Statistical plan and claim limits

- Report all seed-level results, paired differences, means, and standard deviations.
- Three seeds are a minimum stability check, not strong evidence for precise training-randomness intervals.
- Use paired source-cluster bootstrap for uncertainty conditional on trained checkpoints, preserving all compared predictions for each sampled source.
- Add a contiguous-time-block sensitivity analysis if feasible; source clustering alone does not account for every temporal dependence.
- Do not present events as independent training replicates.
- Limit primary hypotheses; label category-specific findings exploratory and account for multiplicity if formal tests are used.
- Report raw and adjusted/stratified summaries rather than treating candidate-count control as a complete causal identification strategy.
- A zero-time ablation measures the utility of explicit time features in this architecture. It does not prove semantic understanding of time or remove temporal order.
- Confirmation requires a separately held-out dataset or evaluation stream after freezing the protocol. New seeds on an already inspected test set are not an untouched confirmation.

## 11. Correctness tests before execution

Annotation:
- strictly earlier timestamps only;
- same-time groups remain indivisible;
- first-event and first-pair sentinels;
- pre-test Explore becoming online Return;
- exact boundaries at 1 hour, 1 day, and 1 week;
- duplicate event-row identities and one-to-one joins;
- split transitions retain permitted past history.

Sampling:
- source identity retained;
- no current/same-time known positive as a negative;
- no future interaction used to build historical pools;
- historical draws belong to strict source history;
- deterministic seed behavior;
- historical and nonhistorical pools are disjoint;
- nonhistorical draws never occur in the source's strict-past history;
- destination universe contains only globally strict-prior destination IDs;
- one negative per retained positive in every condition; no fallback;
- identical eligibility masks and retained positives across all conditions;
- excluded events still enter histories and affect subsequent novelty/pools;
- full-stream batches are preserved; loss normalization and empty-batch handling are correct;
- no negative updates to model memory/history.

Evaluation:
- identical candidates, eligible masks, and tie convention across paired models;
- subgroup counts sum back to aggregate totals;
- weighted subgroup MRR reconstructs aggregate MRR;
- original score outputs unchanged by annotation-only instrumentation;
- fresh independent state/warmup for stateful evaluation;
- all artifacts and checkpoints hashed and source versions recorded.

## 12. Proposed implementation files

Names are proposed; inspect repository conventions before implementation.

- `scripts/analyze_recency_inactivity.py`: annotation and joined subgroup analysis.
- `tests/test_recency_inactivity.py`: chronological annotation and aggregation tests.
- Shared sampler extension in `src/TGB_TPNet/utils/utils.py` or a focused shared module: disjoint historical/nonhistorical sampling, strict-prior universe, and shared loss-eligibility mask.
- `src/TGB_TPNet/utils/load_configs.py`: explicit sampler configuration.
- TGAT launcher/trainer configuration plumbing: expose negative strategy, mask the loss without pruning the historical stream, preserve full-stream batches, and record pool policy, mask hash, exclusion counts, and effective settings.
- `tests/test_training_negative_sampling.py`: sampler contracts and reproducibility.
- A small matrix submission script: only after analysis and approval.
- Output manifest/JSON/CSV tables and a beginner-friendly report, kept separate from raw run artifacts.

Do not broaden changes across all vendored architectures unnecessarily.

## 13. Execution gates and deliverables

Gate 1 — approve definitions and plan.
Deliverable: this plan plus literature positioning.

Gate 2 — complete data-only analysis and existing-checkpoint subgroup tables.
Deliverable: gap distributions, strict novelty relabeling, candidate coverage, preliminary time-feature differences, and a shared training-mask retention audit. Stop for a design decision if filtering leaves insufficient Explore or gap-category support; do not silently add a fallback. No retraining is necessary unless evidence files are insufficient.

Gate 3 — approve frozen experimental protocol.
Deliverable: exact four conditions, seed schedule, practical guardrails, sampler contract, and compute estimate. Resolve baseline reruns and checkpoint retention before launch.

Gate 4 — one bounded smoke test per condition, followed by the 12-run matrix if checks pass.
Deliverable: validation logs and immutable manifests. Avoid repeated unnecessary smoke rounds.

Gate 5 — consolidated analysis and report.
Deliverable: paired results, gap-specific plots, guardrail assessment, and honest supported/unsupported hypotheses.

Gate 6 — optional replication.
Choose TGN and/or another dataset only if justified by the first experiment; obtain separate approval for added compute.

## 14. Professor-ready summary

We observed that elapsed-time features help TGAT rank connections that were unseen before testing. We will first determine how this advantage varies with the time since the source's last interaction, using strict first-time labels and controlled candidate comparisons. We will then train four TGAT conditions on identical eligible positive events, comparing learned versus zero time features and one historical versus one nonhistorical negative. Both negative pools must exist, they cannot overlap, and excluded positives remain in the historical stream. There is no mixture or fallback. The contribution is not inventing historical negatives; it is examining the interaction between source inactivity, explicit temporal features, and first-time connection prediction, while checking Return and Standard-performance trade-offs and documenting the restricted training-loss population.
