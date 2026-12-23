# Direction A | Can a score adjustment replace retraining?

**Current decision** · [One dissertation question, evidence and stopping rules](research-decision.md). Use this for scope and sequencing.

[Roadmap](roadmap.md) · [Prior work](novelty-review.md) · [Phase 3 plan](phase-3-plan.md) · [Efficiency supplement](research-direction.md)

**Design proposal, 22 December 2026.** This adds a study after the existing sampler experiment. It does not turn inspected Wikipedia or Reviews data into untouched evidence. Freeze a versioned run sheet and analysis code before each new comparison. The proposed weighted trainer has not been implemented or run.

## Existing Wikipedia replay

Run from the repository root with the original [12 runs](phase-2/inputs.csv), processed stream and saved SQLite scores. The exact checkpoint and event hashes are in the linked table. Raw inputs remain outside Git.

```bash
.venv/bin/python -m scripts.learning_pilot
```

The [script](../../scripts/learning_pilot.py) verifies file and schedule identities, replays official ranks, and checks that the prior catalog is covered. It uses saved CPU scores, so it estimates fixed-score behavior. It does not independently validate legacy training or prove the same scores will be returned when a model receives shorter lists. Check replay parity before generalizing.

Of 23,621 test edits, the 2,544 first-time edits lose 16 globally new answers. All remaining 2,528 discoveries have an unfamiliar competitor. Of 21,077 returns, 13,881 have another eligible familiar page. No minimum history of four is required. Each full-list comparison in [learning.csv](catalog-pilot/learning.csv) uses the exact rows for its corresponding within-group comparison. Counts differ from the five-way and mixed-list tests by design.

Columns A through D refer to [the training grid](roadmap.md). Interaction means (C−D)−(A−B). Average within paired training seeds before aggregating. Use 10,000 paired editor resamples with seed 2026, 95% pointwise percentile intervals, then equal editor weights as a sensitivity check. On familiar choices, the interaction with equal editor weights is +.0169 [.0043, .0294]. On unfamiliar choices it is −.0022 [−.0078, .0035]. The latter edit-weighted interval narrowly excludes zero but the seeds disagree. These intervals condition on the fitted models. They do not measure training randomness. Seed 2 used a different validation implementation from 0 and 1. Report this and check a common validation replay before attributing effects to the encoder.

## 1. Population and candidate rules

Use TGB chronological train, validation and test splits. Keep timestamp groups intact. For each event (source, destination, time), identify destinations previously observed globally in the destination role. Split those into familiar F and unfamiliar U for this source using strictly earlier outgoing history. Remove all current positives for that source from both rival pools. Rank the correct destination once, excluding globally new answers for the main analysis. Report counts and a sensitivity giving unreachable answers zero credit. Preserve all events for subsequent history, including rows excluded from training or evaluation. Update after completing the entire timestamp. Never update state with a negative.

Draw over unique eligible destination IDs, never a list containing repeated interactions. Record the global count and age distribution of selected rivals, both as unweighted exposure and weighted by the loss. Identical exposure does not equalize weighted popularity. Before attributing a difference to familiarity, repeat the key low/high comparison with training rivals matched on prior global count and last activity on a common retained cohort. Run the unmatched policy on that same cohort too. If support collapses or effects vanish, report a mixture of familiarity and activity effects.

Train only on rows with both negative groups available, recording exclusions by reason, return status and prior activity. The primary evaluation uses previously observed answers with at least one same-group competitor, separately for returns and discoveries. No requirement for opposite-group competitors. Require both negative groups for group-score diagnostics. Also show the common subset where both groups could supply training rivals. Report candidate counts, sources, eligibility losses, timestamp resolution and role mapping for each stream.

For UCI reconstruct the catalog from events. Official candidate lists omit familiar alternatives on 8,224 of 8,976 test events. Use chronological row IDs and verify source, destination and timestamp because triples can repeat. Check singleton, shuffled, batched and chunked scoring, tie rates and pre-sigmoid logits. Block the comparison if scores change rank with query layout beyond documented numerical tolerance. For TGN replay all positives chronologically, score before updating memory, and verify negative and within-timestamp order invariance.

## 2. Hold exposure fixed and change the penalty

For every retained training row and epoch draw one rival uniformly from F and one uniformly from U. Precompute both schedules with independently keyed random streams. Hash ordered IDs, histories, masks, batches and initial parameters. All conditions in a seed use both rivals in the same order, the same positive, graph history, optimization schedule, batches and number of steps. Sampled rivals are alternatives, never assumed permanent non-links.

Let λ be the share of the negative loss assigned to F. Each row contributes

```text
Lλ = [BCE(correct, 1) + λ BCE(familiar rival, 0) + (1−λ) BCE(unfamiliar rival, 0)] / 2
```

Use stable binary cross-entropy on raw logits. The total negative weight stays one. λ=.8 means that a mistake on the familiar rival counts four times as much as a mistake on the unfamiliar rival. Both are always shown. This changes the expected emphasis of a mixture without changing exposure. A stochastic one-rival sampler has different gradient noise. Test a separate one-rival bridge before extrapolating to it.

|Stage|Conditions|Cost per stream|
|---|---|---:|
|Core TGAT|λ=.2, .5, .8 × learned elapsed time, zero encoder output × seeds 0, 1, 2|18 fresh fits|
|Timing control|λ=.2, .8 × constant encoder input with the same underlying graph × three seeds|6 additional fits|
|Mechanism check, if reordering replicates|λ=.2, .8 × both time settings with training adjustment × three seeds|12 additional fits|
|Architecture check|TGN with λ=.2, .8 × both time settings × three seeds, plus .5 if testing the numeric prediction|12 or 18 additional fits|

Run engineering smoke tests first. Unit-test gradients and sampled pairs, tie handling, strictly prior timing, membership lookup and identical-seed no-change replay. The existing [sampler](../../models/recency_sampling.py) only implements the two extremes. It cannot run this design unchanged. Use 50 epochs for the new primary fixed-step comparison, with no early stopping, and the last checkpoint for all cells. Report validation-selected checkpoints separately under one common schedule. Verify that model variants differ only in the encoder treatment. Do not compare a 50-epoch model to an early-stopped model as a pure treatment effect.

## 3. Predict the result before training

Under an unrestricted pointwise BCE optimum, the score before the sigmoid is the log of the positive density divided by the weighted negative density. This [established result](https://arxiv.org/abs/2005.09863) supplies a benchmark. For a given history and candidate, group membership is fixed. Holding the eligible population and conditional rival draws fixed makes the negative mass for a familiar candidate proportional to λ and for an unfamiliar one proportional to 1−λ. Excluding other simultaneous positives is part of the fixed draw rule. On shared positive and negative support, relative to λ=.5, predict

```text
familiar logit change   = log(.5 / λ)
unfamiliar change       = log(.5 / (1−λ))
relative priority shift = log((1−λ) / λ)
```

Compare .5 adjusted to .2 against the retrained .2 model, and .5 adjusted to .8 against the retrained .8 model separately. Report unadjusted midpoint comparisons as well. Both extremes could move in the same direction relative to the midpoint.

At .8 the predicted familiar-minus-unfamiliar margin falls by log 4, about 1.386. At .2 it rises by the same amount. A model with limited history or shared parameters need not attain the optimum. Unique timestamps do not provide replicated conditional densities. Treat the numerical prediction as a benchmark for model behavior, never an identity on observed data. The old A/C extremes have zero negative mass in one group, so neither supports this finite correction.

**Three distinct tests.**

1. **Absolute shift.** Adjust the balanced model with the predicted constants and compare against the corresponding retrained model on identical queries. For each group report the mean candidate-wise change and root mean squared deviation from its predicted change. Separately record per-event changes in mean F minus mean U raw logits, using rival groups only and weighting events equally. Also compare unadjusted and validation-fitted global and history-dependent offsets. Check overall and group-conditional MRR and rank agreement. No adjustment can use the true outcome at prediction.
2. **Reordering.** A common group offset, even a query-specific one, preserves within-group ranks. Measure true-answer ranks within each group and the share of rival pairs whose order changes. Compare paired changes across weights with differences between seeds at the same weight. For large catalogs use a fixed uniform sample of up to 256 distinct unordered pairs per event and group, common across models. Treat transitions to or from ties as half-disagreements. Same-weight seed variation is a descriptive noise check. Matched-seed weight effects are the intervention.
3. **Training adjustment.** If the within-group effect replicates, add the two fixed constants above to each candidate's logit **inside the training loss**, including the positive according to its prior membership. No new fitted parameters. Compare with ordinary weighted training and apply the same adjustment only after training as a control. At scoring report both the base and adjusted scores. Attenuation of reordering would be consistent with the model otherwise spending capacity on group separation. The modification also changes gradients, so this alone does not identify an internal representation.

## 4. Decide what the evidence permits

Write W(g, λ, t) for MRR against only alternatives in the answer's own group g, with t indicating whether the time encoder is enabled. For each group report the signed emphasis effect D(t) = W(g,.8,t) − W(g,.2,t). The time interaction is I = D(on) − D(off). A larger I need not mean a better absolute score. Rank penalties from inside and outside the group add to rank minus one, with half credit for ties. Reciprocal ranks do not add.

* **Primary tests.** The four D effects and two I effects form one family per confirmatory stream. Use simultaneous Bonferroni percentile intervals at 1−.05/6 on paired source bootstraps (50,000 resamples, seed 2026). Use the same sampled sources across cells within a contrast and retain their complete event history. Report event weights first, source weights second. Show seed-specific estimates, including sign changes. Also recompute with contiguous 128-event blocks for temporal dependence. A source interval is conditional on trained seeds and the observed stream. It cannot establish precision across training runs.
* **Practical decision.** Propose .005 MRR as the smallest actionable difference, equivalent to moving one in 100 answers from second to first with everything else unchanged. Show .002 and .010 sensitivities. Call an effect practically supported only if its adjusted interval clears the margin and all three seed point estimates share its sign. An interval entirely inside ±.005 supports small mean effects for that comparison. Otherwise remain unresolved. No pooled claim when effects reverse under equal-source weights. Before locking, simulate precision on validation and increase paired seeds or report underpowered contrasts if seed variation or sparse groups dominate. Minimum 100 events and 30 sources per reported inferential slice.
* **Interpretation.** Meaningful D alone rejects a group-priority-only account for that group. I is evidence that explicit encoder treatment changes the effect. To claim timing specificity require constant-input and global-activity controls. If D is small but order disagreements are large, report cancellation. Treat replacement as secondary until its own family is frozen. For each of two target weights, two encoder states and two outcomes, check three paired contrasts between adjusted and retrained models. Require both full and within-group MRR intervals entirely inside ±.005, and an upper bound on excess pair disagreement below .01 relative to average disagreement across distinct retrained seeds at the same weight. Use simultaneous Bonferroni intervals over all 24 contrasts with 50,000 paired source draws and a declared one percentage point tolerance. Report separately if no adjustment works equally well. Limit the decision to the declared populations and budgets. Failure of a single numeric adjustment does not establish within-group changes.
* **Rivals and time.** Compare prior global popularity and last activity, source recency, personal frequency and a time-decayed structural baseline. Match sampled rivals by prior global count and time since last appearance within a factor of 1.25 on each quantity after adding one, reporting unmatched losses. Treat the matched subsets as diagnostics. Preserve the [original inactivity question](../RECENCY_EXPLORE_RESEARCH_PLAN.md) with gaps under an hour, one hour to a day, one day to a week, and a week or longer, plus no prior history. Use physical units after checking timestamps. Suppress sub-day interpretations on daily data. Cross tabulate activity and available history size. Compare short and long gaps only on shared support. A gap association is not the causal effect of waiting.

## 5. Transfer and boundaries

Wikipedia is exploratory. Use UCI to develop and check the procedure, starting with the already running endpoint jobs. Amazon is a rare-return and scale test. For a discovery panel draw a fixed random sample within predeclared activity bins with known inclusion probabilities and score every eligible destination on those sampled events. Determine and document panel size from validation throughput before looking at outcomes. Weight by inverse inclusion probabilities and account for panel sampling in uncertainty, or restrict conclusions to the panel. If unaffordable report the original sampled-list study only.

For independent confirmation screen tgbl-lastfm then tgbl-enron for prior access, feasible throughput, valid roles, timing and sufficient observations of both outcomes. Never select by model effects. Record the reason for exclusions and choose one stream before viewing comparative outcomes. The score-budget gate for Direction B must not veto a valid learning study. Freeze the code commit, hashes, seeds, contrasts, margins, training budget, exclusions, inference and transfer criteria in an immutable issue entry before running. Require the same meaningful sign on UCI and the locked stream to claim transfer for that contrast. Keep architecture claims limited to separately replicated comparisons. Publish no universal claim from a failed replication.
