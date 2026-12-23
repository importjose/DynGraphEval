# What does a temporal graph model learn from its wrong answers?

**Start here** · [Detailed plan and completion criteria](plan.md) · [Download the interactive HTML](plan.html)

**Current decision** · [One dissertation question, evidence and stopping rules](research-decision.md). Use this for scope and sequencing.

**Dissertation roadmap · 22 December 2026 · Proposed experiments**

[Evidence and literature review](novelty-review.md) · [Experimental protocol](training-intervention.md) · [Wikipedia replay](catalog-pilot/learning.csv) · [Phase 3 commitments](phase-3-plan.md) · [Efficiency study](research-direction.md)

**Direction A is the dissertation.** If we change which mistakes a model practices, does it learn to choose a better destination, or does it just give familiar destinations a higher or lower score? Does knowing how much time has passed change the answer?

**Direction B supports it.** Can we measure those differences reliably without scoring every candidate? A useful shortcut would make the research cheaper. The main question remains answerable if the shortcut fails.

## One example explains the distinction

Alex has edited Earth and Mars. Today Alex edits Jupiter for the first time. We ask four different questions.

|Test|What a correct answer demonstrates|
|---|---|
|Will Alex return to a familiar page, before we show any choices?|A prediction about the kind of next interaction.|
|Jupiter, Earth or Mars?|The model can win by always choosing the unfamiliar option.|
|Jupiter, Saturn or Venus, all unfamiliar?|It must distinguish between unfamiliar options. Global popularity might be enough.|
|If Alex instead returns to Earth, Earth or Mars?|It must distinguish between familiar options. The most recent edit might be enough.|

Now imagine moving every unfamiliar page up by ten points. That could fix the second test. It cannot change the order of Jupiter and Saturn, or Earth and Mars. **This gives us a way to disprove the simple shortcut explanation.** If retraining reliably changes either of those orders, adjusting the two groups alone cannot reproduce the change.

## Why this is still a research question

The [closest public preprint](https://arxiv.org/abs/2607.27861) already separates four kinds of candidate comparisons and shows that the apparent benefit of a time module can reverse. [ATNSF](https://ijcai.org/proceedings/2026/302) already varies training mixtures. [SNAM](https://arxiv.org/abs/2610.04869) already compares changing training negatives with adjusting scores. The earlier proposal understated these overlaps.

The narrower opportunity is to **predict the score change an ideal model would make under a new training emphasis, hold the actual training examples fixed, and locate where that prediction fails with and without elapsed time**. If it fails, we can test whether giving the model the predicted adjustment during training prevents the unexpected changes in ranking. This would tell a researcher when a scoring adjustment is sufficient and when a training choice changes the ranking itself. The [novelty review](novelty-review.md) identifies the overlap and conditions for abandoning this claim.

## What our existing models tell us

TGAT is the graph model. Its explicit time encoder represents how old earlier interactions are. Turning it off leaves chronological history available. During training, each real interaction is paired with a wrong destination, called a negative. Familiar means the same source previously interacted with the destination. It says nothing about what the person knows.

|What the model trained against|Time enabled|Time output zeroed|
|---|---|---|
|Unfamiliar alternatives|A|B|
|Familiar alternatives|C|D|

**New exploratory replay.** We used the saved Wikipedia scores for all three seeds. We removed the entire opposite group, retained every eligible previously observed candidate in the answer's group, and required at least one rival. Mean reciprocal rank (MRR) gives 1 for first, .5 for second and .25 for fourth. Higher is better. Compare columns within a row. The two tasks have different numbers of choices.

|Question|Edits|A|B|C|D|Time gain A−B|Time gain C−D|
|---|---:|---:|---:|---:|---:|---:|---:|
|Which familiar page?|13,881|.8123|.6942|.7961|.6520|+.1181|+.1441|
|Which unfamiliar page?|2,528|.0586|.0191|.0422|.0078|+.0395|+.0344|

* **Returns.** Time helped C relative to D by .0260 more than it helped A relative to B. The difference was positive in all seeds. The paired editor interval was [.0130, .0387]. A still scored higher than C. A larger time gain does not make C the winner.
* **Discoveries.** A beat C by .0165 with only unfamiliar pages present. A blanket preference for unfamiliar pages cannot account for that gap. The difference between the two time gains was −.0051. One seed reversed direction and equal editor weighting gave an interval spanning zero. The interaction is unresolved.
* **What remains open.** A and C saw different wrong answers. Either group received zero negative training weight in one condition. We cannot infer what happens when both groups are practiced, or attribute any effect to a specific internal mechanism. Even within-group changes can reflect globally popular or recently active destinations.

These are descriptions of trained checkpoints on previously examined data. [Reproduction and limitations](training-intervention.md#existing-wikipedia-replay) include the excluded events, uncertainty and input identities.

## The questions, in priority order

|Question|Why it matters|How we answer it|
|---|---|---|
|A1. Does changing training emphasis reorder destinations within the same group?|A group preference can inflate a score without improving choice within that group.|Show models the same right answer and same two wrong answers. Change only how heavily the two mistakes count. Compare retraining with a fixed adjustment.|
|A2. Does elapsed time change that effect?|The benefit attributed to time might depend on what mistakes training rewards.|Cross each weighting with time on and off. Repeat key comparisons with constant input and controls for global destination activity.|
|A3. When does it matter for people and models?|Frequent users, long absences, rare returns and different architectures can change conclusions.|Compare short and long inactivity on common support, equal events and equal people, TGAT and a separately audited TGN.|
|A4. What should a practitioner do?|A more complex predictor needs a measurable advantage over cheap alternatives.|Compare personal recency, global popularity, frequency, structural proximity, a fixed score correction and retraining. Only test a learned return decision if history predicts it reliably.|
|B. Can we recover the same scientific conclusion at lower cost?|A cheap method can predict the overall winner while getting the time effect wrong.|Estimate the very same within-group differences and time interactions. Measure error, abstentions, storage and elapsed time against equally funded whole-event audits.|

## Experimental sequence

|Stage|Work and decision|Deliverable|
|---|---|---|
|1–2. Keep the evidence|[Weighting](phase-1.md) and [separate abilities](phase-2.md) explain why a benchmark winner is ambiguous. Treat them as motivation and replication of related findings.|Retain the original results and failures.|
|3. Verify transfer now|Verify existing Amazon and UCI jobs before interpreting them. Complete [the promised comparisons](phase-3-research-guide.md). Reproduce the table above on UCI using missing-candidate rescoring. For Amazon prioritize within-return and a prespecified discovery panel. Check inactivity, weighting and baselines.|One table per question with coverage, checkpoint identities and paired uncertainty. This phase cannot answer the new weighted-training question.|
|4A. Test the explanation|On UCI run six controlled TGAT settings across three seeds after loss and replay checks. Compare balanced training plus a fixed adjustment against actual retraining. Run the decisive controls before making mechanism claims.|Evidence for group preference, within-group changes, both or neither. A null result does not authorize a larger sweep by itself.|
|4B. Test practical alternatives|Use [the original Phase 4 comparisons](https://github.com/importjose/DynGraphEval/issues/18) as baselines and conditional extensions. If a learned gate passes the [Brier criterion](phase-3-research-guide.md), compare it against a fixed mixture and both specialists. Keep the target group hidden at prediction.|A decision on whether extra model complexity earns its cost.|
|5. Try to break the claim|Lock the [final protocol](https://github.com/importjose/DynGraphEval/issues/19) before opening an independent stream. Reproduce the key contrast with memory-based TGN only after state replay checks. Report every failure and cost.|A scoped result for the tested architecture, populations and conditions.|
|Parallel B, optional|Use existing dense scores first. Spend no new GPU budget on efficiency until the full reference is trustworthy. Stop if matched simple audits win.|Reusable evaluation code or a negative result about when shortcuts mislead.|

**How to decide what to build.** If retraining adds no practically meaningful ranking change and the predicted adjustment reproduces mixed choices, prefer a simple adjustment on the tested task. If retraining reorders candidates but accuracy is unchanged, report behavioral change without benefit. If it improves discovery at a material cost to returns, show that trade-off separately. If both improve on fresh data against strong baselines, investigate the gain further. A finding about time requires evidence about the difference between time conditions.

**Immediate next action.** Verify and join the UCI runs by chronological event index, then score missing destinations and reproduce the two-row table. Leave the running jobs and the existing issue acceptance criteria intact. No new training is implied by this proposal.
