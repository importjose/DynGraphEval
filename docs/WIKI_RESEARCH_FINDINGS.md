# DynGraphEval research handoff
21 December 2026. Dissertation working record for José Delgado. This document preserves the reasoning, results, limits and recovery steps from the Wikipedia study and the Amazon Reviews replication. This public summary omits operational details. The professor-style questions came from a simulated review.

### Where we stopped
Wikipedia has 12 completed TGAT runs and a completed exploratory analysis of familiarity. The latest local Review files show a dataset audit and smoke tests. Twelve full jobs were submitted remotely. Their final states and results are unverified here. No new training strategy has been run.

### What have we learned?
On the same 1,644 first-time edits, training with unfamiliar alternatives won under the official benchmark. Training with familiar alternatives won when the competing pages came from the editor’s own history. The winner can change even when both lists contain exactly four alternatives.

The key distinction is between finding the right new page and rejecting pages the editor already knows. A did better at choosing among new pages. C did better when the true page was new and all competing pages were familiar. On repeat edits, A generally led. Neither result establishes a universally superior training strategy.

A also ranked familiar pages above comparable unfamiliar ones much more often than C. Reducing that tendency in A helped first-time edits and hurt repeats. A preference for familiarity can be useful when repeats are common. Calling it a defect requires a prediction objective.

## 1. What exactly did we change?
### What does familiar mean?
A page is familiar to an editor if that editor edited it strictly before the prediction timestamp. A first-time edit is a new editor–page pair. A repeat edit returns to a previously edited page. A page can be popular globally and unfamiliar to this editor. Familiarity says nothing about whether the person has read the page.

### What is a negative?
Suppose Alex previously edited Mars and Earth and now edits Jupiter for the first time. Jupiter is the positive. Mars can be a negative now even though it was a positive yesterday. In the controlled training and sampling analyses, negatives exclude all of Alex’s positives at this timestamp. History updates only after the timestamp group.

### What did we train?
|Condition|One incorrect page per eligible edit|Time encoder|
|---|---|---|
|A|Uniform among previously observed unfamiliar pages|On|
|B|Same policy as A|Zeroed|
|C|Uniform among eligible familiar pages|On|
|D|Same policy as C|Zeroed|

All four use TGAT and pointwise binary cross-entropy. Each uses seeds 0, 1 and 2. Turning off the explicit encoder zeros its output. Chronological history and neighborhood structure remain available. C versus A changes the training sampler with time enabled. B and D help separate that effect from the contribution of elapsed time.

### Why exclude training examples?
Every condition keeps the full 110,232-event training history. Only 55,992 edits contribute loss because both pools must be available. The retained set includes 7,021 first-time and 48,971 repeat edits, representing 1,935 of 6,523 training editors. In 54,239 excluded cases the familiar pool alone was empty. Both pools were empty once.

This common mask makes the training comparison fairer but concentrates supervision on historically active editors. We cannot assume equivalent performance for users with little history. A is a controlled unfamiliar sampler, distinct from the legacy unrestricted random sampler.

## 2. What does each evaluation ask?
For each true edit, TGAT ranks the correct page against alternatives. MRR averages reciprocal rank, with a higher value better. We give exact ties their midrank. K denotes incorrect pages only. A list with K = 4 contains five pages including the answer.

### Three ways to test Alex’s Jupiter edit
|Protocol|What competes with Jupiter?|
|---|---|
|Standard|The official TGB list. It can include familiar pages such as Mars and unfamiliar pages such as Venus.|
|Online|Other pages Alex previously edited, including eligible earlier test edits. If Mars and Earth qualify, they compete.|
|Frozen|Eligible pages from Alex’s history before the test period. If Earth first appeared during testing, only Mars competes.|

Online and frozen describe the alternative lists. They do not imply that the network is retrained during the test. First-time and repeat labels use strictly earlier interactions, including those earlier in testing. A page new at the test boundary can become a repeat later. This happened in 4,320 test events.

### Who can be scored?
|Test slice|Standard|Online|Frozen|
|---|---|---|---|
|First-time|2,544|1,644|1,569|
|Repeat|21,077|13,881|13,525|
|All|23,621|15,525|15,094|

Online loses 900 first-time and 7,196 repeat edits because no eligible alternative remains. If Alex only edited Jupiter and now returns to Jupiter, removing the true page leaves no competitor. This is why comparisons between evaluation protocols must use shared edits.

### How should we compare MRR?
Compare models within a row. Compare the model gaps across rows on the same events. Raw MRR can increase when lists get shorter or easier. A change in that number alone cannot show that a model learned more. Training alternatives determine what the model learns from. Evaluation alternatives determine which distinctions earn credit.

## 3. Does the winner change, and does time explain it?
### Mean MRR across the three seeds
|Evaluation and slice|Events|A|B|C|D|
|---|---|---|---|---|---|
|Standard, all|23,621|.4399|.2334|.2625|.0464|
|Standard, matched first|1,644|.0451|.0177|.0303|.0085|
|Online, first|1,644|.4016|.3608|.4718|.3994|
|Standard, matched repeat|13,881|.4610|.2015|.2905|.0413|
|Online, repeat|13,881|.8123|.6942|.7961|.6520|
|Online, all|15,525|.7688|.6589|.7618|.6253|
|Frozen, first|1,569|.4216|.3755|.4967|.4143|
|Frozen, repeat|13,525|.8174|.7000|.8009|.6609|

On the matched first-time edits, C minus A changes from −0.0148 to +0.0702. The paired change is +0.0850, with a 95% editor bootstrap interval of [+0.0734, +0.0977]. The three seed changes were +0.0902, +0.0917 and +0.0732. For repeats, the gap narrows from −0.1704 to −0.0162. A retains the lead.

### Why are +0.0702 and +0.0316 different?
On online first-time edits, C leads A by 0.0702. With the encoder off, D already leads B by 0.0386. Subtracting those advantages gives 0.0316. Equivalently, enabling time adds 0.0725 under familiar training and 0.0408 under unfamiliar training. The interaction is (C − D) − (A − B), computed before rounding.

That interaction was −0.0055 under standard scoring and +0.0316 online. The paired shift was +0.0372 [+0.0238, +0.0508]. The online repeat interaction was also positive at +0.0260. Evaluation changes the apparent relative benefit of time. The encoder alone does not explain the reversal.

## 4. Could list length or inactivity explain the result?
### Question one. Is inactivity just a proxy for list length?
The initial analysis compared first-time online edits across four gaps since the editor’s previous activity. We then gave comparable candidate counts equal weight across groups. This retained 770 of 1,644 events and left each original list intact.

|Time since last activity|All events|Raw C − A|Retained|Adjusted C − A|
|---|---|---|---|---|
|Under one hour|413|+.0341|109|+.0656|
|One hour to one day|414|+.0590|119|+.0544|
|One day to one week|492|+.0913|250|+.1101|
|At least one week|325|+.0986|292|+.1132|

The adjusted week versus under-hour difference is +0.0476 [−0.0114, +0.1061]. The time interaction difference is +0.0467 [−0.0292, +0.1210]. Both intervals include zero. C’s advantage persists within bands, but the evidence for a growing advantage with inactivity is inconclusive.

### Question two. Does the protocol effect survive equal list sizes?
For each K, use the same first-time edits and compare C − A for the K most recent distinct familiar alternatives versus K randomly sampled official alternatives. Positive shifts favor C more on familiar lists.

|K|Shift in C − A|Pointwise 95% interval|
|---|---|---|
|1|+.1342|[+.1214, +.1477]|
|2|+.1687|[+.1517, +.1874]|
|4|+.1729|[+.1516, +.1955]|
|8|+.1412|[+.1163, +.1674]|
|16|+.0805|[+.0564, +.1126]|
|32|+.0324|[+.0134, +.0564]|

At K = 4, C − A was −0.1084 on sampled official pages, −0.1113 when restricted to previously observed official pages, and +0.0645 on familiar pages. List size alone cannot explain this reversal. The shift stays positive at every K. That does not imply a decisive winner in every individual cell.

## 5. Can a shortcut win, and what if we mix pages?
### Could a simple rule win the first-time slice?
Yes. On online first-time edits, the correct page is the only unfamiliar one. A rule that puts unfamiliar pages first wins by construction. It cannot identify the right page among several new ones.

|Simple ranking rule|First-time MRR|Repeat MRR|
|---|---|---|
|Unfamiliar first|1.0000|.3746|
|Familiar first|.2133|.3746|
|Most recently edited by this editor|.2133|.8719|
|Global prior popularity|.3787|.4855|
|Random order, expectation|.4115|.4771|

These are slice-specific results. A rule cannot use the unknown outcome to decide which slice it is in. The random baseline averages over random orderings. The preference rules give tied pages midranks.

### What happens when both kinds of alternatives compete?
We held the true edits fixed within each slice. The first-time slice has 989 edits and the repeat slice has 7,369. Each row uses four incorrect pages. A positive difference favors C.

|Familiar|Unfamiliar|First-time C − A|Repeat C − A|
|---|---|---|---|
|0|4|−.1153|−.1161|
|1|3|−.0413|−.0661|
|2|2|+.0006|−.0423|
|3|1|+.0352|−.0258|
|4|0|+.0645|−.0121|

At two of each, the first-time interval is [−0.0157, +0.0163]. There is no clear winner. With four familiar alternatives on repeat edits, A scores 0.7884 and C scores 0.7763. C can predict a repeat. A still has an advantage.

The first-time cohorts shrink to 657, 401 and 262 at K = 8, 16 and 32. Larger histories select different editors. Use the common 262-event cohort in mixed.csv to compare K while holding the population fixed. There is no universal 50% crossover threshold.

## 6. Can C identify the right unfamiliar page?
### Why winning on a mixed list is ambiguous
C might win by distinguishing among unfamiliar pages, by demoting familiar distractions, or by doing both. To separate these abilities, we rescored subsets of the same lists using the saved scores. The correct first-time page remained in every subset.

### Same 401 first-time edits, same sampled alternatives
|Incorrect alternatives|A MRR|C MRR|C − A|95% interval|
|---|---|---|---|---|
|8 familiar and 8 unfamiliar|.2286|.2641|+.0355|[+.0166, +.0508]|
|Only the 8 unfamiliar|.4537|.4022|−.0515|[−.0883, −.0205]|
|Only the 8 familiar|.2823|.3508|+.0684|[+.0475, +.0920]|

C won with eight incorrect unfamiliar choices present. Once we removed the familiar pages, the same eight unfamiliar choices favored A. Adding the familiar distractions to those unfamiliar pages shifted the gap by +0.0870 [+0.0628, +0.1163]. This is an observed ranking effect. It does not reveal the internal mechanism by itself.

### Does the result depend on that example?
We checked 25%, 50% and 75% familiar alternatives at K = 4, 8, 16 and 32. After removing familiar competitors, A’s mean MRR was higher in all 12 configurations and all 36 configuration-by-seed comparisons. Nine of the 12 pointwise intervals excluded zero. The three largest-list intervals included zero. The comparisons share data and models, so they are not independent replications.

### What did we revise?
We first suspected C had learned a general aversion to familiar pages. A better question is how often each model chooses a familiar page when neither page is the right answer. This avoids confusing a model’s ability to select the true page with its tendency to favor a category of pages.

The matched subset evidence is preserved in matched_ac.csv. The shift rows measure mixed minus unfamiliar-only for each model and the corresponding difference between models.

## 7. Does familiarity itself influence ranking?
### Two incorrect pages compete
Using the four-alternative cohort, we compared each editor’s four latest eligible familiar pages against sampled unfamiliar pages. A tie counts half. Average within event first. These percentages measure how often the familiar wrong page scored higher, not prediction accuracy.

|Slice|Events|A|C|
|---|---|---|---|
|First-time, original|989|77.5%|54.0%|
|Repeat, original|7,369|79.3%|53.2%|
|All, original|8,358|79.1%|53.3%|
|First-time, matched|981|73.3%|47.6%|
|Repeat, matched|7,350|76.1%|49.8%|
|All, matched|8,331|75.7%|49.5%|

Within an event we matched each familiar page to the nearest unfamiliar one by log global prior edit count and log seconds since its last global edit. Each larger value could be at most 1.25 times the smaller. Matching permits reuse. Events need at least one match. The pooled C − A gap was −26.2 percentage points [−30.1, −22.2]. A looser factor of two gave −25.5 points. Other differences between pages may remain. Near 50% does not establish an unbiased model.

### Can one score adjustment reproduce C?
For each seed we subtracted one constant from every familiar score in A, including familiar targets. We chose the constant to mimic C’s pooled preference on four editor folds and tested on the fifth, rotating across five folds. Adjusted A reached 53.2% versus C’s 53.3% before matching. The adjustment never used the target’s novelty to choose a rule.

|Two familiar and two unfamiliar|A|Adjusted A|C|
|---|---|---|---|
|First-time|.4949|.6544|.4955|
|Repeat|.8191|.7755|.7768|
|All eligible|.7808|.7612|.7436|

Adjusted A gains 0.1595 on first-time edits and loses 0.0436 on repeats. Repeats dominate, so overall MRR drops by 0.0196. Matching one preference rate cannot reproduce all rankings. This uses test-set cross-fitting because validation page scores were unavailable. Treat it as a diagnostic only.

## 8. What should we do next?
### First, freeze the Review comparison
Before reading model results, date a protocol specifying eligibility, event weighting, candidate pools, seeds and primary contrasts. Use first-time events shared by standard and online evaluation. Report the change in C − A and in (C − D) − (A − B) between protocols, each with paired uncertainty. Show repeats and all events separately. Document any results already seen.

### Why Review is a useful stress test
|Audit item|Wikipedia|Amazon Reviews|
|---|---|---|
|Training interactions|110,232|3,413,837|
|Loss eligible|55,992|2,713,479|
|Eligible repeats|48,971|6,261|
|Repeat share of eligible training|87.46%|0.23%|
|Test interactions|23,621|728,919|
|First-time test interactions|2,544|727,704|
|First-time with online alternatives|1,644|685,560|

Review is overwhelmingly first-time. Only 1,215 test events are repeats before eligibility filtering. Report counts and uncertainty instead of promising equivalent repeat evidence. A method that sacrifices repeat accuracy could look good in aggregate on Review and poor on Wiki. Report both slices even if the overall winner changes.

### What cannot transfer directly?
The Review audit found day-level timestamps and no sub-day inactivity support. Keep simultaneous events grouped. Choose day-based bands using training and validation support. The four-band Wiki adjustment cannot be copied directly. Freeze cohort definitions before measuring effects.

Review uses separate user and product identities and joint scoring. Check candidate coverage and availability of raw per-page scores before attempting mixture, exclusion or preference diagnostics. The Wiki replay assumes official lists cover the needed destination universe. Verify that assumption independently for Review. If missing, design a separate scoring pass with retained checkpoints and common fixed lists.

### Then validate the diagnostic
Save per-page validation scores. Estimate a single familiarity adjustment on validation only and lock it before an independent evaluation. Compare unchanged A, adjusted A and C on the same candidates. Report overall and slice MRR, preference and coverage. Do not use knowledge of a future repeat to choose the adjustment.

## 9. Should we train a hybrid?
### What the two independent reviewers agreed on
The argument for another experiment is that matching familiarity within a training example may reduce a shortcut. The argument against an immediate sweep is that changing the total frequency of familiar negatives can masquerade as a benefit of matching. We need a control with exactly the same exposure.

### Why standard random and 50/50 are different
Uniform sampling over eligible pages gives the familiar pool its share of available pages. Averaging that probability over the 55,992 Wiki training events gives about 1.03%. A balanced sampler chooses a family by a fair coin. Even 50% familiar negatives differs from 87.46% familiar positives. The old unrestricted baseline also allowed future pages and collisions, making it unsuitable for isolating this effect.

|Arm|Proposed rule for one negative|Wiki familiar share|
|---|---|---|
|A, complete|Always unfamiliar|0%|
|C, complete|Always familiar|100%|
|E, proposed|Uniform over the eligible union|About 1.03%|
|F, proposed|Shuffle G’s family assignments within each batch|87.46%|
|G, proposed|Match the positive’s familiarity|87.46%|

For F, shuffle only the family labels. Draw from each recipient’s own valid pool. For G, use familiar negatives for repeats and unfamiliar negatives for first-time events. Both preserve family counts within a batch. Pointwise BCE scores examples individually, so matching does not guarantee that familiarity disappears from predictions.

### Decision and budget
Defer new training until the replication and validation checks. The minimal F versus G comparison costs six runs. Adding E makes nine across seeds 0, 1 and 2. Keep time enabled, the common mask, prior-only histories, same-time exclusions, one negative, loss, model, stopping rule and evaluation fixed. Verify schedule pairing and compare within seeds.

On Review, F and G would each have only 0.23% familiar negatives. Quantify how many assignments actually differ before spending GPU time. Earlier letters E–G referred to different proposals. Use descriptive names in manifests. A 25/50/75% sweep, a partial match and a learned exploration gate remain optional ideas. Any gate must use only pre-event information.

## 10. Evidence map and publication guardrails
### Where to verify each claim
Paths are relative to DynGraphEval. The analysis targets generate these reports locally.

|Location|What to check|
|---|---|
|docs/recency_explore_study/08_PHASE2_AUDIT_LOG.md|Mask, populations, legacy sampling risks|
|reports/tgat-wiki/|scores.csv, contrasts.csv, novelty.csv and candidate_adjusted.csv|
|reports/wiki-robustness/full/|inputs.csv, settings.json and replay_audit.csv identify the runs and scoring checks|
|Same folder|statistics.csv, equal.csv, mixed.csv, primary.csv and coverage tables contain paired comparisons|
|Same folder|baselines.csv, matched_ac.csv and preference.csv contain later diagnostics|
|reports/tgbl-review/|REPORT.md, summary.json and preflight.json document feasibility only|

### What is the strength of the evidence?
Wiki results average three fitted seeds. The controlled lists use 20 fixed draws without replacement within each draw, shared by models. The paired analyses use 10,000 editor bootstrap samples with all events of a sampled editor kept together. Intervals are pointwise, conditional on fitted models and draws. They do not quantify all training randomness or correct for exploring multiple hypotheses.

All Wiki test scores in this analysis use the legacy CPU scoring path. Seeds 0 and 1 used CPU validation. Seed 2 used joint MPS validation before CPU test replay. Validation sampled one intact batch per 20. Across 12 runs, all 15,525 online ranks per run replayed without a reciprocal-rank change. This checks score reconstruction. It does not establish identical CPU and GPU checkpoint selection.

### What should a future session avoid claiming?
The finding is that evaluation composition changes which abilities receive credit. Familiarity preference is measured behavior. It is not proof of a causal internal mechanism. Post-hoc Wiki analyses are exploratory. Do not describe an adjusted score as a validated deployment improvement, a nonsignificant contrast as equivalence, or a submitted Review job as a completed replication.
