# Does changing five choices change the result?

23 December 2026 · [Design](../phase-3-research-guide.md) · [Wikipedia results by seed and weighting](wiki-swap.csv)

**Yes on the selected Wikipedia edits. A clear winner reversal remains unproven.** Keep the correct page and four rivals fixed. Replace the other five rivals with pages from the opposite group. Familiar means the editor edited that page strictly earlier. Higher mean reciprocal rank is better.

|Answer|Ten choices including the answer|A|C|C minus A, 95% interval|
|---|---|---:|---:|---:|
|New to editor|All new to editor|.496|.395|−.100 [−.126, −.078]|
|New to editor|Five new, five familiar|.376|.390|+.014 [−.002, +.029]|
|Return|All familiar|.689|.682|−.007 [−.019, +.004]|
|Return|Five new, five familiar|.748|.681|−.067 [−.082, −.049]|

The discovery gap shifted +.114 [.099, .132]. Both models scored lower, with A losing more. The mixed gap includes zero. On returns the gap shifted −.059 [−.072, −.047]. All three seeds agree on the direction of each shift. Across groups we also change page popularity and recency, so this isolates a sampling policy at fixed length, without identifying a single cause.

## Could C just favor unfamiliar pages?

- A rule that ties all five unfamiliar pages first scores 1/3 on discoveries and 1/8 on returns using midranks. C scored .390 and .681. With just the five unfamiliar pages C scored .536 versus .457 expected for a uniform random order. A led C by .111 there. C can rank within that group on average, though simpler cues could explain how.
- Moving unfamiliar pages first while preserving A's ranking within each group scores .648 on discoveries and .152 on returns. This rule exceeds C on discoveries at a large cost on returns. It never needs to see which page is correct.
- Compared with A, C placed .384 fewer familiar rivals above new answers on average and .680 more unfamiliar rivals above return answers, counting ties as half. This describes rankings only.

## What the independent reviewer challenged

The [original prediction](../phase-3-plan.md) of A leading on familiar-list returns failed in the Amazon and UCI averages. Amazon reversed direction in one seed. On Wikipedia A led on average. There is no consistent return winner.

Removing all 13,393 Amazon discoveries where the product had never appeared globally leaves 672,167. Official A .0407 beats C .0183. With familiar rivals C .4709 beats A .3603. Both scored 1.0 against familiar rivals on the excluded rows. The [Amazon analysis](../../../scripts/review_paired.py) now verifies test order against every recorded split hash. The transfer compared online candidate hashes across runs. Official list equality was not independently verified. Two replacements were run at a later revision. No relevant scoring change was identified.

## Scope and reproduction

Run `.venv/bin/python -m scripts.wiki_swap` with the local Wikipedia score caches. It verifies archived official ranks for 12 runs. Reuse the six A/C score sets across 20 paired draws per event. Exclude simultaneous positives and sample strictly prior rivals. For the ten-choice swap we retain 874 of 2,544 discoveries (324 editors) and 3,356 of 21,077 returns (153 editors). Requiring nine familiar rivals disproportionately selects active editors. Excluding seven globally new pages leaves a discovery shift of +.114. The estimates are exploratory and reuse prior study data.

Intervals resample editors 10,000 times with paired conditions and fixed draws and trained models. The independent reviewer reconstructed labels and reproduced all eight event-weighted means for previously observed answers from saved lists and penalties. Shuffling exported slots checks the design, not model sensitivity to input order. Fresh inference, neighborhood timing audits, additional controls and replication on Amazon and UCI remain open.

To fetch the 12 A/C checkpoints and summaries only, run `.venv/bin/python -m scripts.fetch_swap` from the repo. Verify replay before using fresh scores. No new cluster training is needed for this comparison.
