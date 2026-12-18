# Paper plan: when and how explicit time encoding helps temporal GNNs

## Objective and scope

**Primary question:** When does explicit elapsed-time information improve temporal link prediction beyond historical-neighbor selection and node memory?

**Secondary questions:** Do learned encoder parameters help? How much timing precision matters? Does time act differently through TGN attention and memory messages?

This document specifies the research execution order, then the manuscript order. No proposed result is assumed to hold. Existing wiki runs are exploratory evidence, not a confirmatory test set. The current binning operation acts on relative ages, not calendar timestamps or event ordering.

## Phase 1 — Audit and freeze the experimental protocol

**Do this before any more large training sweeps.** The five-reviewer consolidation and finding classifications are recorded in [`PHASE1_AUDIT.md`](PHASE1_AUDIT.md). Seed propagation and NoEnc/FixedEnc parity have received an initial code-and-test correction; the Phase 1 exit gate remains closed pending metric, causal, and provenance work.

### Tasks

1. Inventory every existing result by dataset, architecture, intervention, seed, job, checkpoint hash, and code version. Assign one of: exploratory-valid, known-invalid, or unresolved. Do not delete historical evidence.
2. Mark historical TGAT/GraphMixer scaling runs invalid as training-time scaling comparisons; their transform was applied only at evaluation. Keep the new binned runs separate.
3. Fix/test the NoEnc train/evaluation mismatch before using that ablation again.
4. Audit actual RNG seeding. The vendored loop has used a run-loop index for seeding; confirm that requested seeds 0, 1, and 2 genuinely produce different initializations, not merely different filenames.
5. Verify timestamp units from dataset preprocessing/source documentation. Record any shift, normalization, rounding, and dtype conversion. Test first-event memory gaps and equal-timestamp events.
6. Audit causal access, temporal splits, memory reset/replay, and how padding is handled. Confirm negatives cannot alter memory.
7. Explain why historical evaluations scored 14,469 events while the diagnostic included 23,621 positives. **Implemented:** frozen and online Recency protocols now record eligibility, exclusion reasons, candidate counts, and matched-event Standard MRR; fresh evaluation outputs are still required.
8. Record experiment identity and immutable checkpoint hash with all outputs. Include actual seed, transformation formula, width, architecture hyperparameters, train/validation negative sampling, early stopping, dataset version, code commit and dirty-diff hash, and evaluator settings.
9. Preserve raw per-event ranks, event IDs, strata, and candidate-set identifiers. Aggregate JSONs alone are insufficient for paired analysis.

### Deliverables

- `docs/EXPERIMENT_PROTOCOL.md`: definitions and evaluation rules.
- An experiment registry recording valid/invalid/unresolved runs and reasons.
- CPU unit tests and small integration tests for train/validation/warmup/test transformation parity, causal cutoffs, and real seed changes.

### Exit gate

A tiny run for each architecture passes the tests, saves correct provenance, and can be re-evaluated consistently. No unexplained event exclusion or seed mismatch remains. Do not launch the main matrix before this gate passes.

## Phase 2 — Measure actual encoder inputs

**Purpose:** select scientifically meaningful widths and distinguish encoder paths.

### Tasks

1. Add streaming counters/histograms at the actual encoder call sites, avoiding collection of every tensor in memory.
2. Label inputs by split, architecture, positive/negative query, query-node age versus neighbor age, recursion depth, and TGN attention versus message path.
3. Exclude padding from valid-neighbor occupancy statistics but report its frequency separately. Query-node age-zero features must not inflate neighbor bin-zero counts.
4. Measure counts, quantiles, nonzero-age fraction, occupied bins, bin-zero fraction, and bin-label entropy. Report first-event memory gaps separately.
5. Collect train and validation diagnostics first. Test diagnostics are descriptive only, not a way to select widths.
6. Compare instrumented TGN message ages with the existing previous-interaction proxy. Document any difference caused by deferred batch updates.
7. Verify that enabling instrumentation leaves predictions unchanged with the same model state and RNG state.

### Deliverables

- `diagnostics/<dataset>/<run-id>/encoder_input_stats.json`.
- A figure showing age distributions and bin occupancy by path.
- A short explanation of the month-bin collapse seen in the wiki pilot, with the scope limits of the first-hop proxy made explicit.

### Exit gate

Actual age distributions, timestamp units, and path labels are validated. Select an initial width grid using training information; lock it before evaluating new test predictions.

## Phase 3 — Core experiment: does explicit elapsed time help?

Run matched experiments **within each architecture**, not TGN-versus-GraphMixer as an encoder-only contrast.

### Conditions

| ID | Encoder condition | Question |
|---|---|---|
| C0 | Original continuous cosine encoder | Reference configuration |
| C1 | Continuous cosine encoder, frequencies and phases fixed at initialization | Do learned encoder parameters help? |
| C2 | Age-independent learned constant `1 + b`, initialized at the baseline `φ(0)=1` using the existing encoder bias | Does varying elapsed time help beyond a learned constant feature? |
| C3 | Encoder output forced to an all-zero vector | Does the constant-feature choice affect the apparent ablation effect? |

For GraphMixer, C0 and C1 are the **same native fixed-encoder condition**: run it only once. C2 deliberately allows a trainable constant encoder for this comparison; document this difference. Other graph/memory mechanisms remain unchanged. Use the same padding mask in every condition. Do not call C2/C3 an entirely time-free model: temporal sampling and memory order remain.

### Configuration

- Dataset: `tgbl-wiki` initially.
- Models: TGN, TGAT, GraphMixer.
- Seeds: 0, 1, 2, with genuine paired RNG seeds checked in Phase 1.
- Keep architecture dimensions, optimizer, learning-rate schedule, batch size, neighbor count, sampler, train negatives, validation protocol, and stopping rule matched.
- Use the same validation selection rule for every condition; do not select models by test MRR.
- Treat unequal parameter budgets explicitly; freezing reduces trainable parameters but not feature dimension.

### Budget

11 distinct architecture-condition cells × 3 seeds = **33 training jobs**. Run one seed of all cells first as an implementation check, then complete the remaining seeds. Those pilot jobs may count toward the matrix only if the protocol remains unchanged.

### Deliverables and exit gate

A primary comparison table with per-seed scores and paired differences C0–C1, C0–C2, and C2–C3. Inspect learning curves for failed optimization rather than interpreting all poor scores as lost temporal information.

## Phase 4 — Precision experiment: how much timing detail matters?

### Exact transformations

For relative age Δ and bin width W in verified original timestamp units:

| ID | Encoder input | Interpretation |
|---|---|---|
| P0 | Δ | Raw continuous reference (reuse C0 if protocol matches) |
| P1 | Δ / W | Continuous input at a matched numerical scale |
| P2 | floor(Δ / W) | Discrete bin index: current binning implementation |
| P3 | W × floor(Δ / W) | Quantized elapsed time, retaining original units |

P1 versus P2 is the primary within-width comparison for discarding within-bin precision. P0 versus P3 is a complementary comparison that retains original units. Neither isolates optimization dynamics perfectly; this is why both are useful. Do not compare P0 and P2 alone and attribute everything to precision.

### Ordered execution

1. On wiki, start with **5 minutes, 15 minutes, 1 hour, and 1 day**, assuming seconds are verified. Add 1/30 minutes only if training/validation evidence warrants the extra resolution.
2. First run TGN and TGAT, seed 0, with P1/P2/P3: 2 architectures × 4 widths × 3 transforms = **24 pilot jobs**.
3. Select two informative widths using the locked validation rule: one preserving substantial variation and one collapsing it. Record the rule and selection before inspecting additional test results. This selection is exploratory, not confirmatory.
4. Complete those two widths for all three architectures and all three seeds: 3 × 2 × 3 × 3 = **54 matrix jobs**, with eligible pilot cells reused. Existing C0 runs supply P0 references.
5. Keep week/month as descriptive collapse controls from the exploratory pilot; do not spend a full seed sweep on them unless an explicit hypothesis requires it.
6. New TGN/TGAT/GraphMixer controls must use the corrected shared transform path. Do not reuse the invalid historical TGAT/GraphMixer scaling results.

### Deliverables

- Performance-versus-width curves with seed uncertainty.
- Paired P1–P2 and P0–P3 differences.
- Occupancy plots aligned with performance curves, not a claim that occupancy alone explains performance.

## Phase 5 — Mechanism: where does time help?

Run only after Phases 3–4 reveal an interpretable contrast.

### A. TGN path-specific intervention

Choose one continuous setting and one informative bin width, then compare:

1. Both attention and message paths keep normal age features.
2. Attention ages constant; message ages unchanged.
3. Message ages constant; attention ages unchanged.
4. Both paths constant.

Use the same shared encoder parameterization as the baseline; override path inputs rather than introducing independent encoder parameters. Shared learned parameters couple the paths, so these are architecture interventions, not isolated causal mechanisms in a physical system. Reset and replay memory for every evaluated condition.

Start with one setting × four conditions × three seeds = **12 cells**, reusing matching controls where possible.

### B. Neighbor-sampling interaction

For TGN and TGAT, compare recent versus uniform historical-neighbor sampling under C0 and C2, with three seeds. Keep neighbor count and strict-past cutoff fixed. Both training and evaluation must use the specified sampler, with controlled sampler RNG.

2 models × 2 samplers × 2 conditions × 3 seeds = **24 cells**, including reusable recent-sampler controls.

### Deliverables

A path-specific ablation table and sampler × time-feature interaction plot. Claims should explain whether encoder utility depends on other temporal information routes, not simply label attention scores as causal explanations.

## Phase 6 — Generalization beyond wiki

### Dataset selection

Provisional additional datasets: **`tgbl-review` and `tgbl-coin`**, subject to checking compute cost, available edge/node features, directedness, timestamp semantics, and task compatibility first. Replace a dataset only for a documented reason, not because its results weaken the hypothesis.

### Ordered execution

1. Produce Phase 2 diagnostics and a one-epoch feasibility run for each additional dataset.
2. Adapt the width grid to training age distributions. Report both physical widths and occupancy so “day” is not assumed comparable across datasets.
3. Run the Phase 3 core matrix for each dataset: 33 jobs per dataset, **66 total**.
4. Run a reduced precision matrix with one architecture and two widths per new dataset: P1/P2/P3 × 2 widths × 3 seeds = **18 jobs per dataset**. Choose the architecture based on the scientific question and available budget before inspecting those datasets' test results.
5. Expand architecture coverage only if budget permits or the reduced matrix exposes a meaningful interaction worth confirming.

### Deliverables and exit gate

Cross-dataset table showing which effects replicate and which depend on the data. If only wiki is completed, narrow the paper's claims to wiki rather than presenting general conclusions about all dynamic graphs.

## Phase 7 — Statistics, evaluation coverage, and robustness

Set analysis rules before the main matrix finishes.

- Primary endpoint: Standard MRR difference between matched conditions on identical events/candidate sets.
- Secondary endpoints: Recency MRR, Return/Explore, and prespecified activity/age strata.
- Report the native eligible population of each metric and a matched-event comparison where meaningful. Never silently average metrics on different event populations.
- Keep evaluation-negative randomness fixed across paired conditions; vary training seeds independently of candidate-set generation.
- Report per-seed values, mean paired difference, standard deviation, and interval method. Three seeds give weak uncertainty estimates: show the raw seed points rather than overselling a narrow interval.
- For headline claims, increase to **five paired seeds** when feasible. Seeds measure optimization variability, not uncertainty over all possible datasets.
- Do not use an IID edge bootstrap as the sole confidence argument: events sharing sources and time are dependent. A prespecified source-cluster or temporal-block bootstrap can complement seed variability, with assumptions documented.
- Predefine primary contrasts; label the rest exploratory or address multiple comparisons. Do not pick the best seed, width, or metric after examining test results.
- Report runtime, memory use, training failures/timeouts, and tuning budgets.

### Deliverables

A reproducible analysis command generating the main tables/figures from the registry and per-event outputs, plus a completeness report listing missing cells and excluded runs.

## Phase 8 — Manuscript writing order and content

Write Methods and Experimental Setup early. Write the abstract and final introduction **last**, after the evidence is known.

### 1. Introduction

- Problem: temporal graph architectures contain multiple routes for temporal information.
- Gap: explicit time encoding is often evaluated without separating learned bases, time precision, and temporal sampling/memory.
- Contributions: controlled intervention protocol, measured age distributions, multi-model/multi-dataset findings supported by actual results.
- Avoid announcing that time encoding is universally useful or useless.

### 2. Background and related work

- Define continuous-time events, relative age, historical neighborhoods, and stateful memory.
- Explain cosine encoders and fixed/trainable parameters.
- Distinguish time encoding from sequence position, event binning, calendar features, and temporal sampling.
- Relate to TGAT, TGN, GraphMixer, temporal benchmark protocols, and relevant time-encoding/ablation literature after a dedicated literature review.

### 3. Research questions and intervention definitions

- State the four questions from the objective.
- Define C0–C3 and P0–P3 mathematically.
- Specify units, rounding, bin boundaries, padding, and first-event handling.
- Explain what each intervention removes and what temporal information remains.

### 4. Experimental setup

- Dataset statistics and splits; actual encoder-input distributions.
- Architectures, seeds, training and stopping rules, candidate sets and scored-event coverage.
- Compute budgets and paired statistical analysis.
- Point to exact configuration files and the reproducibility registry.

### 5. Results: does explicit age information help?

- Phase 3 core table and paired seed differences.
- Fixed versus trainable encoders; constant-age versus zero-output controls.
- Discuss null results as well as positive ones.

### 6. Results: how much precision is necessary?

- Phase 4 matched-scale and original-unit quantization contrasts.
- Age-bin occupancy figure explaining what coarse bins erase.
- Show differences across datasets; do not declare “one hour optimal” from a single seed/grid.

### 7. Mechanism and robustness

- TGN attention/message-path ablations and sampling interactions.
- Return/Explore and prespecified activity strata, with coverage/candidate-set caveats.
- Confirm what generalizes beyond wiki.

### 8. Discussion and limitations

- Conditional design guidance, grounded in measured effects.
- Distinguish data information loss from optimization/inductive-bias changes.
- Limits: selected architectures/datasets, seed count, sampling, metrics, shared encoder parameters, and exploratory reuse of wiki test results.

### 9. Conclusion

- Answer each research question at the strength justified by the evidence.
- State open questions without presenting unrun experiments as findings.

### Appendix and reproducibility package

- Full per-seed results, hyperparameters, transformation tests, code/version manifests, all width sweeps, failed-run accounting, and dataset-unit documentation.
- One command to regenerate each table and figure.
- Include a correction log for historical invalid runs; do not include them as valid experimental evidence.

## Immediate next implementation milestone

**Only Phases 1–2 first.** Audit RNG seeds, NoEnc parity, timestamp units, and scored-event coverage; implement exact encoder-path diagnostics and a trustworthy experiment registry. Then approve the precise Phase 3 run matrix and estimated GPU cost. Do not submit hundreds of jobs before those checks pass.
