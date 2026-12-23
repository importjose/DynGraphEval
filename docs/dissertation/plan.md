# What does a dynamic GNN learn to use?

**Dissertation research plan · Version 1 · Proposed, before new training**

If we show a model the same examples but change which mistakes cost more, does it change how it ranks people, what it remembers about them, or how it uses that information?

**End goal.** Produce a tested explanation of when a change in training affects ranking, whether recent contact helps explain it, and where our evidence stops. Deliver a reproducible evaluation framework and a dissertation chapter that reports positive, negative and inconclusive results.

## 01 · Start with Alice

Alice messaged Bob yesterday and Charlie today. Both are familiar contacts. We ask the model who she will message next. Charlie is more recent, but either person could be the right answer.

|Question|What we test|What a failure means|
|---|---|---|
|Can it see the difference?|Does the model receive distinguishable histories when we swap who was contacted last?|The input or architecture may hide the difference.|
|Can we read it back?|Can a separate predictor identify the most recent contact from the model’s stored numbers?|This particular predictor could not recover it.|
|Does it use the difference?|Does the original model change its preference when we reverse the order of those contacts?|The tested change had no detectable effect on this decision.|
|Did training cause a change?|Do those answers differ when the same mistakes carry different costs?|The training effect may be small or our estimate may be too uncertain.|

A **dynamic graph** records connections over time. A **graph neural network (GNN)** turns that history into numbers called embeddings. Its encoder creates those numbers. Its scoring head uses them to rank candidates. A probe is a separate predictor trained to read a specific fact from frozen embeddings. A successful probe cannot tell us on its own what the original head used.

A **return** means the user interacted with that destination before. A **discovery** is their first recorded interaction with it. Familiarity describes the recorded history. A person's real-world knowledge is unknown.

## 02 · What we already know

**Completed evidence.** We tested the same ten-choice question with five competitors swapped. Model A practiced against unfamiliar alternatives. Model C practiced against familiar ones. Both used the same model family, TGAT, with elapsed-time information.

|Dataset|New choices only, A / C|Five new and five familiar, A / C|Change in the gap (C minus A)|
|---|---:|---:|---:|
|Wikipedia|.496 / .395|.376 / .390|+.114|
|UCI messages|.482 / .384|.376 / .379|+.101|
|Amazon Reviews|.685 / .231|.446 / .312|+.319|

These are discoveries. Mean reciprocal rank (MRR) gives 1 for first place, ½ for second and ⅓ for third. Higher is better. The final column uses unrounded scores. C gained ground on all three streams. Its small mixed-list leads on Wikipedia and UCI were inconclusive. On returns, the swap moved the gap in the opposite direction on all three.

**Why we need another experiment.** A and C practiced on different examples. That prevents us from isolating the effect of the penalty. On Wikipedia, penalizing familiar items after training improved discovery MRR by .025 and cost .006 on returns. The overall gain was just .00037. A uniform penalty cannot change Bob’s position relative to Charlie because both are familiar.

**Warning from the pilot.** We swapped the latest contact in a small symmetric graph. All six UCI checkpoints tied the candidates exactly. Adding one earlier interaction made all six respond, with one favoring the older contact. The extra interaction also changed neighborhood structure. This toy example demonstrates why we need controls before claiming a model learned recency.

[Controlled results](phase-3/controlled.md) · [Score adjustment](offset/README.md) · [Six-checkpoint counterexample](novelty-verdict.md)

## 03 · Questions we will answer

**Primary question Q1.** When all training examples are identical, does changing the relative cost of familiar mistakes alter the model’s ability to rank candidates within the same group?

Test returns against familiar rivals and discoveries against unfamiliar rivals. Measure correct-answer MRR, rank changes and how often candidate pairs reverse. A simple familiarity bonus cannot cause within-group reversals. A change in position can help or hurt, so report both direction and accuracy.

**Q2 · Observability.** Under what conditions can TGAT distinguish who was contacted more recently? Compare the histories the model actually receives, including neighbor limits, features and timestamps. This is a prerequisite for interpreting Q3 and Q4.

**Q3 · Encoding.** Does changing the loss weight change how reliably a probe can recover the more recent of two familiar contacts from frozen embeddings? Compare held-out accuracy with raw inputs, random encoders and shuffled labels.

**Q4 · Utilization.** Does the same change in training alter how the original scorer responds to reversing relative recency, even if probe accuracy is demonstrably similar? Use the same held-out pairs for both tests.

**Q5 · Explicit time.** Does disabling the elapsed-time encoder change the training effect in Q1? Chronological neighborhood order remains available. A positive result warrants a constant-input control and activity controls before attributing it specifically to elapsed time.

Q1 is the main ranking study. Q2–Q4 are the mechanism study. Q5 is a planned comparison in the same training runs. The mechanism study starts with recency among familiar candidates. A first-time pair has no earlier contact time.

## 04 · First milestone — prove the test works

**No large training run yet.** Build a small generator with a known answer. Use synthetic histories to check the measurement before asking what a trained model does.

1. Create paired histories with two users and two familiar destinations. At times 10 and 20, each user contacts a different destination and then switches. At time 30, query the first user. Reverse the assignments in the paired history. Keep both candidates, source schedules, pair counts, destination activity and the query time fixed.
2. Generate three cases. In the blind case the users have identical observable histories. In an informative case the users have distinguishable earlier histories. In a sham case change history inside the model’s sampled neighborhood while preserving the queried pair’s recency. A sham is a comparison edit that leaves the fact of interest intact. Match the number of changed messages, layer, age, degree and two-hop activity. Reject unmatched edits and publish the loss of coverage. Randomize candidate order, counterbalance the more active user and vary time gaps.
3. Make a recency rule that always prefers the more recent contact, a popularity rule based on counts and a deliberately blind rule that always ties. Also test a rule that only sees the earlier activity of neighboring users. If it follows the swap, the edit leaks an alternative cue. Add a known-signal test in which a readable feature is supplied but the scorer can be switched between using and ignoring it.
4. For each edit, verify strict chronology, unchanged counts and candidate labels, absence of unintended neighbor truncation, and restoration of the original outputs after undoing the edit. Check the exact sampled computation inputs. For the blind case, verify identical model-visible features and times up to relabeling of unused IDs. Never select examples because a trained checkpoint reacted.
5. Use 1,000 independent families per case per generator seed (101, 102, 103), giving 3,000 families per case and 600 held-out families per case. A family contains one base graph and its edits. Each informative family includes a matched sham. Keep both versions and every variant of a family in one partition. Split families 60/20/20 for probe training, validation and testing. Keep future contacts out of all inputs.

**Pass criteria.** Zero invariant violations. Restored deterministic scores agree within 0.000001 with unchanged ranks. The recency oracle follows every valid reversal. The blind and count-only rules never change preference. The direct-feature positive probe reaches at least 95% on held-out families. The deliberately ignored but readable feature remains decodable even when the scorer does not respond. Flag shuffled-label performance outside a precomputed 99% permutation band for investigation. Record the fraction of distinguishable inputs and all exclusions.

**Stop rule.** If no informative case is accessible, a control fails, the neighbor-activity rule follows the swap systematically or sham effects exceed the section 07 limit, call the result sensitivity to edited history only. Withhold any recency interpretation. Fix the diagnostic before scaling. A failure of the instrument is a useful result. It does not show that training erased information.

**Deliverables.** Generator, edit ledger, hand-checked examples, automated tests, control scores, a pass/fail report and an independent attempt to break the diagnostic.

## 05 · Second milestone — isolate the training change

**UCI is the development dataset.** Wikipedia and Amazon provide prior evidence. Before opening new comparative results, screen LastFM then Enron for access, chronology, roles, adequate support and compute budget. Lock one previously unexamined stream for confirmation using those criteria alone. If neither qualifies, limit the claim to development evidence.

For every eligible positive event, choose one incorrect familiar destination and one incorrect unfamiliar destination. Every model in a paired seed sees both, in exactly the same order. All current true destinations are excluded from the rivals. A negative means an alternative for this prediction. It can become a real contact later.

|Condition|Familiar mistake|Unfamiliar mistake|Interpretation|
|---|---:|---:|---|
|Low familiar emphasis|20%|80%|Unfamiliar errors cost four times as much.|
|Balanced reference|50%|50%|Both errors cost the same.|
|High familiar emphasis|80%|20%|Familiar errors cost four times as much.|

The percentages are loss weights. Use half the sum of the positive binary cross-entropy and the weighted negative binary cross-entropies. Hold the total negative weight constant. A one-rival sampling ratio would also change exposure and training noise.

**Run budget.** Three weights × two time settings × three paired seeds = 18 fresh TGAT fits on UCI. Save epochs 5, 25 and 50. Epoch 50 is primary. Use identical initial parameters, optimizer, updates, batches, dropout streams and neighbor histories within a seed. No early stopping for the primary comparison. A locked replication adds 18 fits only after the decision in section 08.

**Before launch.** Verify loss and gradients by hand on a tiny batch. Hash schedules, masks, initial weights and ordered event IDs. Repeat one identical-condition smoke run. Require identical schedules and ranks, finite values, and documented numerical tolerance. Check GPU replay and candidate-order invariance. Freeze the code revision, environment, resource estimate, data hashes, validation precision analysis, exclusions, contrasts and thresholds in a versioned issue record. A new revision after results requires a labeled exploratory analysis.

## 06 · Third milestone — measure the effect

**Ranking.** Reconstruct the catalog of destinations observed strictly before each query. Use chronological train, validation and test splits. Process simultaneous events together. Score before updating history. Retain all prior events in history even when excluded from the loss. Training requires both groups of rivals. The primary ranking analysis requires a previously observed answer and at least one rival in its own group. Publish counts of excluded events, users and reasons. Report the common subset and the sensitivity assigning unreachable answers zero credit.

**Probe.** Freeze each encoder. Fit a fresh regularized linear predictor to source and candidate embeddings and prespecified pair interactions. Use a small nonlinear predictor as a sensitivity check. For the primary diagnostic, train one probe per frozen encoder on synthetic training families, tune on synthetic validation families and evaluate on the identical held-out informative pairs used by the original scorer. Keep paired edits together. Use blind families as a separate check. For the real-data sensitivity check fit separate probes on earlier real histories, tune on real validation and test on later real pairs with unequal last-contact times. Do not give the probe timestamps or history counts. Randomize left and right. Repeat with held-out sources. Compare to explicit history, activity-only, input-only, untrained encoder and shuffled-label controls. Cache embeddings once and verify that the original weights never change.

**Original scorer.** Orient each pair so the left item is newer in the first history and older in the second. Keep the candidate identities fixed across both versions and the sham. Record a left win as 1, a tie as ½ and a loss as 0. Subtract the second result from the first. A value of +1 means it followed recency on both versions, 0 means no net preference change and −1 means it favored the older candidate on both. Report the signed mean, absolute changes, ties, raw score differences and the matched sham response.

**Link the two tests.** Run the validated synthetic pairs through models trained on real data. Use a fixed mapping from synthetic roles to model inputs and check feature ranges and neighborhood sizes against development data. Report distribution mismatch. Compare high minus low weight on the same families, with identical probe capacity. If results allow, replay matched edits on real histories as a separate stress test. Synthetic responses alone cannot explain the prevalence of a behavior on real networks.

**Balanced readout check.** Train fresh heads under the same balanced objective on each frozen encoder. If differences shrink, the scoring head is a plausible contributor. Avoid swapping heads across unrelated embedding coordinates. Compare adjusted 50/50 scores against each separately retrained extreme. Matching average MRR alone cannot establish equivalent rankings.

## 07 · Evidence rules

Use these as proposed decision thresholds. Validate precision using validation data and freeze the final values before comparative test scoring. Record any change and its reason.

|Decision|Required evidence|
|---|---|
|Ranking effect|High minus low familiar weight in each group, with time on and off. The adjusted interval must lie entirely above +.005 MRR or below −.005. All three paired seeds must agree in sign. Equal-user weighting must preserve direction.|
|Time interaction|Subtract the time-off ranking effect from the time-on effect in each group. Apply the same rule. This tests the explicit encoder treatment.|
|Small mean effect|The entire adjusted interval lies inside ±.005 MRR. Inspect pair reversals separately. Anything spanning the boundary remains unresolved.|
|Comparable probe accuracy|Both probes must pass the control rule below. The interval for high minus low accuracy must lie entirely inside ±.02 accuracy. A nonsignificant difference is insufficient.|
|Changed reliance|The high-minus-low difference in reversal response, corrected for the matched sham, must clear ±.05 on the signed response scale with seed agreement. The sham sensitivity must itself be bounded. A response within the margin is not evidence that all timing information is ignored.|
|Transfer|The same prespecified contrast must clear its threshold in the same direction on the locked stream. A different successful contrast cannot replace it.|

**Ranking uncertainty.** Four within-group effects and two time interactions form one family per stream. Use 50,000 paired source bootstrap draws with seed 2026 and Bonferroni intervals at 1 − .05/6. Report event weights first, equal-user weights second, seed-level results and 128-event temporal block sensitivity. Minimum 100 events and 30 sources per inferential slice. Show .002 and .010 MRR sensitivities. Intervals condition on the fitted models. Three seeds do not establish population-level training uncertainty.

**Mechanism uncertainty.** Use the time-enabled 80/20 versus 20/80 comparison. In each family, use the same base ordering for the swap and the sham. Compute the change in left preference under the swap minus the change under the sham. Subtract this corrected response at low weight from the one at high weight. Average across the three paired training seeds within each family. Resample whole families together across treatments using 50,000 draws. Report all seeds. The time-off diagnostic and nonlinear probe are exploratory.

Use six simultaneous checks with total error budget .05 and Bonferroni allocation .05/6 each.

1. One interval for the difference in primary probe accuracy. Require it inside ±.02 for comparable recoverability.
2. One interval for the corrected response difference. Require it entirely beyond +.05 or −.05, with agreement across training seeds, for changed sensitivity.
3. Two probe checks, one per weight. Require each lower interval bound to exceed the control floor by .02 accuracy. In every resample take the strongest of chance (.50), activity-only, shuffled-label, raw node/edge feature and random-encoder predictors evaluated on those same pairs. Fit control predictors on training families and lock them before testing. An explicit history oracle sets a ceiling and is excluded from the floor. Failure limits attribution to learning.
4. Two sham checks, one per weight. Bound the chance of any sham preference change across the three training seeds in a family. Require a one-sided exact binomial upper bound below .02 per weight. Even with zero changes in 600 independent families, the upper bound is about .008. Use independent family generation and one prespecified sham per family.

Use paired two-sided percentile intervals for the first four checks. If a bootstrap statistic is degenerate, withhold its inferential claim pending a valid boundary analysis. Validate precision before locking. If needed, increase independent family counts before inspecting test effects or report inadequate precision. All practical margins are proposed tolerances. Check the neighborhood-activity rule against the same sham-corrected response on validation and require its held-out response interval to lie inside ±.05 as an additional diagnostic veto, never as a route to passing a failed primary check.

## 08 · Decide and finish

|Finding|Decision|
|---|---|
|Controls fail|Stop interpretation. Report what the model cannot observe or what the test cannot isolate.|
|UCI shows a supported within-group effect|Run the same locked design once on the confirmation stream. No additional weight search.|
|UCI shows no supported within-group effect|Finish the development study. Distinguish bounded small effects from uncertainty. Keep mechanism results exploratory.|
|Only discovery rankings change|Replicate that ranking result. Pair recency cannot directly explain first-time pairs.|
|Time-enabled familiar rankings change and comparable probe accuracy accompanies changed reliance|Report evidence that these models respond differently to an accessible timing signal. Require confirmation before claiming transfer.|
|Probe and reliance both change|Report both, then use the common-head check. Do not claim a single cause.|
|Replication fails|Report the boundary and the conflicting estimates. Do not substitute another dataset.|

**Mechanism transfer requires the same time-enabled familiar ranking effect on both streams, plus all six mechanism checks, the activity veto and the same signed response difference on independently generated held-out families for each stream.** A discovery-only or time-off effect cannot qualify. Even passing this test shows that models trained on different streams respond to synthetic edits. It does not prove that recency caused their real-world ranking differences.

**Definition of done.** Each item below must have a linked artifact or a documented reason a stopping rule prevented it. A null finding can complete the study. An unresolved estimate cannot be reported as equivalence.

- Synthetic generator, controls and adversarial sign-off recorded.
- Frozen run sheet, dataset eligibility, code revision and cost estimate archived.
- Training receipt for every planned cell, including failures, retries and checkpoint hashes.
- Ranking tables, controls, uncertainty intervals, exclusions and seed-level results released.
- Probe and intervention tables linked to the same held-out pairs, plus negative controls.
- Confirmation result or a documented decision to stop before replication.
- Independent reviewer reproduces a sample from raw artifacts and challenges each headline claim.
- One-command reproduction instructions, limitations and a final paper or dissertation chapter delivered.

**Out of scope.** A new GNN architecture, efficiency benchmark, learned switching policy and broad claims about all dynamic GNNs. No training remedy is promised. Consider one only after evidence of reproducible harm.

## 09 · Adversarial review

Two independent AI reviewers examined the draft. This is an internal design review. It does not certify novelty or count as independent replication of the future results.

|Objection|Revision and remaining risk|
|---|---|
|An unrelated edit outside TGAT’s neighborhood guarantees a meaningless zero.|Use a matched edit inside the neighborhood and test an activity-only explanation. If it cannot be ruled out, narrow the claim.|
|An accurate probe can read a shortcut from the inputs.|Compare to raw features and random encoders. Treat the oracle as a ceiling. Keep synthetic and chronological probe fits separate.|
|Zero sham changes could look perfectly certain in a bootstrap.|Use an exact upper bound and count independent graph families, including when no change is observed.|
|A combination of existing techniques is a weak novelty claim.|Require a replicated, falsifiable difference. The symmetry example is an instrument check.|

**Decision before any GPU expansion.** Validate the synthetic controls, settle all thresholds, confirm the test stream, and check the closest unpublished work. Do not present this plan as an approved registration.

## 10 · Novelty and sources

The proposed contribution is a replicable explanation of when training emphasis changes reliance on observable recency, and when graph symmetry prevents that interpretation. The individual techniques have precedents. The combination alone cannot establish novelty.

- [What Do Temporal Graph Learning Models Learn?](https://arxiv.org/abs/2510.09416) studies graph properties and changes to training examples.
- [Back to All-Entity Ranking](https://arxiv.org/abs/2607.27861) studies candidate sensitivity and intervention on familiarity information.
- [DyG2Vec](https://arxiv.org/abs/2210.16906) uses frozen temporal encoders. [Amnesic Probing](https://aclanthology.org/2021.tacl-1.10/) motivates separating recoverability from behavior.
- [Vocabulary-Free Next-Event Prediction](https://arxiv.org/pdf/2611.16063#page=7) motivates random-encoder and input controls. [Decoupling Representation and Classifier](https://arxiv.org/abs/1910.09217) provides precedent for refitting a balanced scoring head.
- [Pathway-Aligned Supervision](https://openreview.net/forum?id=j5v3ya2480) remains a full-text priority check. Verify its overlap before making a novelty claim.
- [Literature review](representation-review.md) · [Earlier research decision](research-decision.md) · [Technical protocol](training-intervention.md) · [Issue 17](https://github.com/importjose/DynGraphEval/issues/17)

This plan governs sequence and scope. The technical protocol provides implementation detail. This is a design document. The proposed training and mechanism experiments have not been run.
