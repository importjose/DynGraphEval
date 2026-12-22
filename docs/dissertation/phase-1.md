# Phase 1 · Why does the Wikipedia winner change?

21 December 2026 · [Issue 15](https://github.com/importjose/DynGraphEval/issues/15) · [Research plan](../DISSERTATION_RESEARCH_PLAN.docx)

**Recency wins for a random eligible edit. C wins for a random eligible editor.** Prolific editors contribute many returns to familiar pages, where recency does especially well. Giving everyone equal weight reduces the share of repeats from 89.4% to 62.1%. Changing that share alone reproduces the order of the three pooled estimates in either direction. It leaves some of the difference in scores unexplained.

## Same predictions, two questions

[Online results](phase-1/groups.csv) for 15,525 edits from 1,453 editors match all six planned values to four decimals. Each edit gets the reciprocal of the true page's rank. For editor weighting we first average within each editor. Higher mean reciprocal rank (MRR) is better.

|Equal weight per|Recency|A|C|C − A (95% interval)|
|---|---:|---:|---:|---:|
|Edit|.8021|.7688|.7618|−.0070 [−.0125, −.0015]|
|Editor|.6499|.6812|.7048|+.0236 [+.0145, +.0328]|

Recency orders pages by the editor's last edit time. A and C are TGAT models trained against unfamiliar and familiar alternatives respectively, with time encoding enabled. We averaged reciprocal ranks over seeds 0, 1 and 2. [Seed-specific C − A](phase-1/seeds.csv) was −.0002, −.0106 and −.0102 per edit and +.0297, +.0228 and +.0184 per editor. Seed 0 was effectively tied per edit.

## Can repeat frequency alone change the order?

On [1,644 first edits of a page by an editor](phase-1/standardize.csv), C beat A by .0702 per edit and recency by .2585. On 13,881 repeats, C trailed A by .0162 and recency by .0758. To isolate the mix, hold those two sets of scores fixed and change only their proportions. Then repeat using editor weights within each outcome. Each edit retains weight 1 divided by its editor's **total** eligible edits before normalization within the outcome. This preserves the original editor average when recombined at its own mix.

|Weights within each outcome|Repeat share|Recency|A|C|C − A (95% interval)|
|---|---:|---:|---:|---:|---:|
|Edit|62.1%|.6224|.6567|.6733|+.0166 [+.0104, +.0227]|
|Editor|89.4%|.7947|.7506|.7452|−.0053 [−.0140, +.0033]|

[All four combinations](phase-1/crossed.csv) show that, at the same repeat share, changing the within-outcome weights still moves C − A by +.0071 at 62.1% or +.0017 at 89.4%. The latter mix leaves A versus C uncertain under editor weights. These are descriptive comparisons. Repeat status is observed after prediction.

## Who contributes to the result?

[Group scores, history sizes, repeat shares and paired intervals](phase-1/groups.csv) use activity and distinct pages before test, including validation. Repeat rate uses eligible test edits. Supervision means at least one training edit contributed loss. Groups overlap across characteristics.

|Editor group|Editors|Edits|First-time share per edit|C − A per edit|C − A per editor|
|---|---:|---:|---:|---:|---:|
|0 prior edits|63|252|29.8%|+.0172|+.0710|
|1–9|564|1,662|39.1%|+.0331|+.0534|
|10–49|483|3,465|13.6%|−.0054|+.0050|
|50 or more|343|10,146|4.4%|−.0147|−.0077|
|No supervised edits|457|2,198|22.8%|+.0087|+.0484|
|Supervised|996|13,327|8.6%|−.0096|+.0123|

The 343 most active by this threshold supplied 65% of eligible edits. Editors above 90% repeats supplied 12,060 edits and favored A under both rules. History size had no simple trend. Among editors with 2–4 prior pages C − A changed from −.0100 to +.0177, while with 5–9 it stayed negative. Training exposure, activity and history overlap, so these comparisons cannot isolate a training effect.

**Eligibility audit.** The [stream audit](../../scripts/phase_one.py) and [training record](../WIKI_RESEARCH_FINDINGS.md) show that 55,992 of 110,232 training edits contributed loss. Requiring both negative pools excluded 54,240 edits and left 4,588 of 6,523 training editors without supervision. All interactions remained in history. After 23,621 validation events, the test split contained 23,621 edits by 2,776 editors. No eligible familiar alternative remained for 900 first edits and 7,196 repeats. Of 1,420 editors affected, 1,323 disappeared entirely and 97 retained some edits.

**Sensitivity.** In [complete histories and volume exclusions](phase-1/groups.csv), keeping only 1,356 editors with every test edit eligible gave C − A of −.0078 and +.0205 per edit and editor. Dropping the top 1, 15 or 73 by eligible count (lower source ID first for ties) left the signs intact. Removing 73 discarded 6,757 edits and reduced the edit gap to −.0023 [−.0090, +.0045]. A's small lead is sensitive to heavy contributors. No online ranking is observed for excluded edits.

## What happens with four alternatives?

![C minus A rises as familiar alternatives replace unfamiliar ones. Only the editor-weighted estimate ends above zero.](phase-1/composition.png)

[Figure data and intervals](phase-1/composition.csv). The same 8,358 edits from 537 editors had at least four alternatives in each pool. We replaced zero through four unfamiliar pages with the most recently edited eligible pages, averaging 20 nested draws of previously observed unfamiliar pages without replacement (seeds 0–19). Points are offset for visibility. At zero familiar pages A led by .1160 per edit and .1457 per editor. At four, C − A reached −.0030 [−.0103, +.0043] and +.0156 [+.0010, +.0305]. The crossover depends on the weighting rule. This selected sample and recency ordering limit generalization to other lists.

## Separate review and decision

**Simulated reviewer, independent Codex agent, 21 December 2026.** The reviewer separately joined the original event files, reversed the standardization and challenged whether editors observed in only one outcome drove the result. We reran the [both outcomes subset](phase-1/groups.csv) of 555 editors and 7,932 edits. C − A was +.00035 [−.00634, +.00719] per edit and +.02082 [+.01045, +.03117] per editor. The A/C sign change disappeared, although recency still won per edit and C per editor.

**Decision.** Retain both weighting rules and report first edits and returns separately in Phase 2. Limit the repeat-share explanation to pooled point rankings. The data do not establish a within-editor mechanism or a universally better sampler.

## Reproduction

[Analysis revision c8383bc](https://github.com/importjose/DynGraphEval/commit/c8383bc0911c7f20d6060e6b75f334bdf9aa66ed) builds on [2cca10f](https://github.com/importjose/DynGraphEval/commit/2cca10f1e3b4c570863f48757eab014985de3d6c). Use the project environment with Matplotlib 3.11.2, the local tgbl-wiki split, all twelve [run artifacts and hashes](phase-1/inputs.csv), checkpoints, per-event files and CPU score caches under data/. These large files are outside Git. From the repository root run

```sh
make wiki-mixed WIKI_ROBUSTNESS_OUT=reports/phase1-replay
.venv/bin/python -m scripts.phase_one
make test
(cd reports/phase1-replay/full && shasum -a 256 -c ../../../docs/dissertation/phase-1/sha256.txt)
```

[Replay code](../../scripts/wiki_candidates.py) uses strictly earlier history, excludes all simultaneous positives, and assigns rank 1 plus the count above plus half the exact ties among alternatives. [Replay audit](phase-1/replay_audit.csv) found zero changed ranks across all 12 runs. We checked split IDs, global IDs, editor, page, time, novelty and eligibility. The four regenerated event files matched the [original artifact hashes](phase-1/sha256.txt). Validation used CPU for seeds 0–1 and MPS for seed 2. All test scores used CPU.

Intervals use the 2.5th and 97.5th percentiles of 10,000 paired editor resamples with replacement (seed 2026). Each sampled editor brings all their edits and every method together. We recompute mix shares for each resample. Intervals are pointwise and conditional on fitted models and candidate draws. They omit training variability and dependence across editors sharing pages.
