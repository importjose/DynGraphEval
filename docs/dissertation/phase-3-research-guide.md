# Phase 3 research guide | Can the choices change which model wins?

[Project roadmap](roadmap.md) · [Issue 17](https://github.com/importjose/DynGraphEval/issues/17) · [Original comparison plan and UCI amendment](phase-3-plan.md) · [Interim evidence](phase-3.md) · [UCI jobs](uci-jobs.md)

**Our goal is to explain what a ranking score rewards.** When someone interacts again, can the model pick the right person, product or page? A high score might come from a much simpler trick. We want to measure how far that trick gets us and when it fails.

This guide preserves the original hypotheses. The fixed-length experiment, shortcut comparisons and decision rules below are follow-up analyses designed after seeing Wikipedia and partial Reviews results. Keep them labeled as such. Record changes and their motivation in issue 17 before looking at additional comparisons.

## Start with one message

Sam has messaged Jo, Lee and three others before. Today Sam messages Kim for the first time.

* Given Jo, Lee and Kim, choosing the only stranger always works on a discovery. The same rule fails when Sam returns to Jo.
* Given Kim and four other strangers, that rule ties all five. To single out Kim, the model needs another signal, possibly just popularity.
* Given five strangers and five familiar people, can the model rank Kim above both groups? If Kim moves from second to sixth because four familiar people score higher, we can count exactly what changed.

A **return** means this source interacted with this destination strictly earlier. A **discovery** means the pair is new to the recorded history. Neither tells us what Sam knows or intends. A **candidate** is a possible answer. The other choices are sampled alternatives, not confirmed dislikes.

## Why these three datasets?

|Stream|Validation returns|What it lets us check|Eligible test returns / discoveries on ten choices|
|---|---:|---|---:|
|Amazon Reviews|0.17%|Can a blanket preference for new products look good when almost every review is new?|1,133 / 574,527|
|UCI messages|62.73%|Does the same pattern appear when both outcomes are common?|5,994 / 2,182|
|Wikipedia edits|90.82%|Does returning to the most recent page explain much of the score?|7,369 / 874|

[Coverage counts](phase-3/support.csv) come before checking score availability. Validation percentages describe all validation events. Counts describe a selected test subset with enough choices. Reviews measure reviews, not purchases. UCI replaces Comment for feasibility. Differences in domains, time resolution and activity prevent attributing a cross-dataset difference to repeat rate alone.

**Can we run the stricter ten-choice experiment?** Yes, based on a local count before scoring. Using the [support calculation](../../scripts/phase_three_support.py), require both mixed eligibility and at least nine same-group alternatives instead of four. Count distinct sources after filtering.

|Stream|Returns (sources)|Discoveries (sources)|
|---|---:|---:|
|Reviews|822 (715)|574,527 (183,486)|
|UCI|5,435 (266)|2,182 (352)|
|Wikipedia|3,356 (153)|874 (324)|

All mixed discoveries survive. Wikipedia loses more than half its mixed returns. Compare retained and excluded users by prior activity and repeat share. Never compare gaps from different cohorts as if only choices changed.

### What we already know

* On [Wikipedia](phase-2.md), for the same 874 discoveries, C trailed A by 0.1104 MRR among five unfamiliar choices. After adding five familiar choices C led by 0.0145, but the interval included zero. C ranked the answer first more often. The longer list changed two things at once.
* On [Reviews](phase-3.md), A led on official lists and C led against familiar alternatives in two available TGAT seeds. These were aggregate scores. Event pairing and strict return labels still need verification.
* Recency beat personal frequency on returns in both native streams. The advantage weakened when Wikipedia was grouped by day. On Reviews, recency versus global popularity remains uncertain.
* UCI jobs were reported running. Completion, valid outputs and model comparisons are separate checks. No UCI winner is assumed.

## Questions and tests

TGAT is our first graph model. A trained against unfamiliar alternatives and C against familiar ones, both with time encoding. B and D are secondary controls without that encoding. Keep TGN as a separate architecture replication. A training label alone does not tell us which rule a model uses.

### 1. Does the choice of alternatives change the winner?

**Why it matters.** A benchmark might reward rejecting familiar choices even when the real task is finding the right new one.

Reproduce official and online familiar rankings on identical eligible events. Freeze history at the test boundary only for a separately labeled sensitivity check. Split by strict return status. We expect C minus A against familiar alternatives to be positive for discoveries and negative for returns. Official lists have their own sizes and sampling rules. Use this first comparison to describe the benchmark.

**Main follow-up test.** Hold the list at ten. On each eligible discovery keep the answer and four unfamiliar alternatives fixed. Compare adding five more unfamiliar alternatives with adding five familiar ones. For returns reverse the groups. Require nine same-group and five opposite-group alternatives for this contrast. Report exclusions separately. The original five-choice and mixed comparisons still use their own eligible populations.

**Primary follow-up outcome** is the event-weighted TGAT discovery change in MRR gap on each stream. Returns are the planned countercheck. For each event compute the C minus A score gap on mixed choices minus the gap on ten same-group choices. A positive discovery contrast means C gains relative to A when familiar choices replace unfamiliar ones. Report both gaps and the paired change. Call it a reversal only if the two gaps have supported opposite signs and the change is supported. If the effect disappears at fixed length, the earlier comparison cannot establish a composition effect alone. This swap tests the whole sampling policy. Popularity and recency may also change. Report their distributions by group.

For example, if A scores .60 and C .50 on ten strangers, the gap is −.10. On mixed lists suppose A scores .40 and C .38. The gap is −.02, a change of +.08. C gained ground but A still won. These are illustrative numbers.

### 2. Is C simply choosing unfamiliar items?

**Why it matters.** Rejecting familiar people and identifying Kim are different skills.

1. Recreate the Phase 2 five-choice tests with the answer plus four alternatives from its group. Expect A to lead C on discoveries. Report all eligible events and repeat on exactly the mixed-list events using the same four alternatives.
2. On balanced lists of five familiar and five unfamiliar including the answer, score two simple rules. Always prefer strangers or always prefer familiar choices, tying within groups. Compare A and C with both rules, random ordering and global popularity on returns and discoveries separately.
3. Count how many of the opposite five outrank the answer, counting ties as half. Compute this for each model and subtract A from C. Fewer familiar choices above a new answer is the precise meaning of avoiding familiar distractions. Also count how often each model puts an unfamiliar item first, splitting credit across ties, on both outcomes.
4. **Give A the shortcut.** Move all unfamiliar choices ahead of all familiar ones, preserving A’s order and ties within each group. Compare this version with ordinary A and C on identical mixed rows. Repeat the transformation for C. Report C minus modified A on discoveries and returns. If modified A scores at least as high as C on discoveries in this sample but scores lower on returns, the shortcut reproduces the observed discovery score at a cost. An interval containing zero leaves the difference unresolved. If C still has a supported lead on discoveries, adding that preference to A is insufficient. Neither result reveals C’s internal mechanism.
5. Check whether the unfamiliar-first rate differs between discoveries and returns. Also compare within sources having both outcomes, averaging each source’s difference equally. Report support before interpreting this check. A difference may reflect the sampled pools.
6. If C favors strangers on both outcomes, hurts returns and shows little within-group skill, its behavior is consistent with a shortcut. If C beats random ordering among strangers, familiarity alone cannot explain that ranking. Check whether popularity also matches it. Uncertain comparisons stay unresolved. Even a win cannot prove reasoning or intent.

### 3. When users return, do we need a graph model?

**Why it matters.** The last contact may be a strong enough predictor. Rank by most recent interaction, personal interaction count and global destination count using prior events only. Expect recency to beat personal frequency. Compare A and C directly to these rules on the same five familiar choices. Separately reproduce the original baseline comparison with up to 999 most recent alternatives and the 4–9 alternative subset. Keep the Wikipedia daily sensitivity check. Coarsening changes eligibility as well as history.

### 4. Can we predict a return before seeing any choices?

**Why it matters.** A future system could choose between a return method and a discovery method only if it can anticipate the outcome.

Use all events including first visits. Reuse [Phase 2](phase-2.md) logistic regression with prior activity, distinct destinations, time gap, repeat rates and cold start. Fit on training only. Compare with constant training rate, running global rate and personal rate. Use Brier error (average squared probability error, lower is better) against the constant as primary. Report calibration, average precision alongside prevalence, and precision and recall at the highest validation threshold maximizing F1. Repeat for users with prior history. Wikipedia showed promise. Reviews found only 20 of 1,215 returns at that threshold. Evaluate UCI before proposing a switch. This test concerns a separate predictor.

## How we keep comparisons fair

1. **Verify inputs.** Inventory dataset, split and mask hashes, code revision, model, training policy, seed, validation schedule, selected checkpoint and output counts. Check job exit and completion markers. Use validation MRR only for checkpoint selection. Verify Amazon replacements and UCI production jobs separately from pilots. Never tune on test.
2. **Rebuild events.** Use TGB chronological splits at the 70th and 85th timestamp percentiles with ties earlier. Read history before the timestamp, exclude all simultaneous positive destinations for the source, then update after the entire timestamp including earlier test history. Join by dataset and chronological row index and verify source, destination and time. UCI has 8,976 test rows but only 8,959 distinct triples. Audit model neighborhoods and memory for same-time leakage. Stop affected comparisons if earlier-only scoring cannot be verified.
3. **Build choices once.** Replay [Phase 2](../../scripts/phase_two.py) separately with its original official pool and seeds. For the new three-stream comparison use 20 draws without replacement within a draw. Uniformly sample familiar alternatives from the most recent 999 eligible prior destinations (break cutoff ties by ascending ID). Uniformly sample unfamiliar alternatives from all globally previously observed destinations absent from this source’s history. Order familiar IDs by descending last interaction time then ascending ID, and unfamiliar IDs by ascending ID. Sample from these pools and NumPy default_rng seeded by [16, test row, draw, group] with zero-based indices and group 0 familiar or 1 unfamiliar. Use the same first four on shared rows and the first five for the opposite group. Use [150, test row, draw] for layout. Flag globally new answers and rerun without them. Extend the original four choices uniformly without replacement from the remaining eligible same-group pool using default_rng([2026, test row, draw, group]). Save ordered candidate IDs and hashes. Shuffle across all positions. Check quotas, duplicates, simultaneous positives, answer positions and count/order shortcuts.
4. **Score identical inputs.** Use the same events and draws across methods and seeds. Score the union once per event and seed with the same prior state, then restrict to each list. Verify shared scores and replay against saved predictions. Official UCI lists omit familiar alternatives on 8,224 test events. Recover missing scores from checkpoints. Never treat absent scores as losses. Report missing rows and block complete claims until resolved.
5. **Measure.** Mean reciprocal rank (MRR) averages 1/rank. First earns 1, second earns 0.5. Higher is better. Use exact midranks for tied scores and Hits@1 and @3 as secondary metrics. Compare random permutations by expected reciprocal rank, not the reciprocal of the average rank. Repeat with uniform random ordering within ties for every method, averaging reciprocal ranks over all tied positions and fractional hits at cutoffs. Five tied answers score .333 by midrank versus .457 by random ordering. Flag tie-sensitive conclusions. Report eligibility, unique sources and losses at every filter.
6. **Quantify uncertainty.** Average per-event paired differences across draws and paired seeds 0, 1, 2. Report each seed. Weight events equally first, then give each source equal weight. Resample sources with replacement 10,000 times (seed 2026), keeping all their events and both conditions together. Use 95% percentile intervals on differences, including the change in gaps. These intervals condition on the trained models and sampled lists. They do not cover new datasets or training randomness.
7. **Limit claims.** Require at least 100 events and 30 sources per slice and all three paired seeds for neural replication. Missing pairs remain exploratory. Intervals touching zero are inconclusive. Flag sign differences across seeds or weights. Report all planned outcomes, including failures. Keep each dataset separate. Reserve a three-stream claim for a supported common direction on all three. For the primary discovery change, require all three seed estimates in the same direction and an event-weighted interval excluding zero. Treat a reversed source-weighted estimate as evidence of weighting sensitivity. Report pointwise intervals without claiming simultaneous coverage. Secondary checks are descriptive.

## What changed after independent review

A separate AI reviewer challenged whether a good ranking among strangers explains C’s advantage over A. It does not answer that question by itself. We added the modified-A comparison, a tie sensitivity check, a distinct sampling procedure for the three datasets and explicit decision rules. A second pass found no blocking design issues and requested the sampling order and uncertainty clarifications incorporated above. This was a review of the plan. The eventual data and results still require an audit.

## Execution order and stopping points

|When|Work|Evidence to save|
|---|---|---|
|While jobs run|Reconstruct strict histories, measure fixed-length support, run simple baselines and candidate checks|Eligibility funnel, candidate hashes, hand-checked examples|
|When outputs arrive|Verify all 12 TGAT cells per dataset and identify missing checkpoints or scores|Run manifest, exclusions and retry list|
|After integrity checks|Score paired A/C comparisons first, then controls and the separate history predictor|Per-seed tables, paired intervals, rank breakdown and calibration|
|Before closing Phase 3|Have an independent reviewer rebuild a sample and challenge leakage, unequal cohorts and every headline claim|Review log and evidence table linking each question to supported, contradicted or unresolved findings|
|Next phase|Only investigate learned switching on a stream if logistic minus training-rate Brier has a negative upper 95% bound under both weights on all events. Compare downstream ranking against each specialist and a fixed mixture on identical choices|Separate Phase 4 protocol before scoring|

**Architecture checkpoint.** Finish the TGAT report independently. Repeat the same paired protocol for TGN with its own verified state replay and three seeds before claiming transfer across architectures. Keep Phase 3 open until TGN is reported or its deferral is explicitly documented in issue 17.

A useful result can be a limit. If rankings depend on the alternatives, report performance separately for returns and discoveries alongside the candidate policy. If simple rules match the observed scores within uncertainty, report that extra value remains unproven. Do not claim equivalence from an inconclusive difference.
