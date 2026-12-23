# Ten choices, three datasets

**The choice of rivals consistently changes the gap between A and C.** A trained against unfamiliar rivals, C against familiar ones. Both use TGAT with explicit time. Familiar means previously observed for this user. On all three streams A ranks new answers better when every option is new to the user. Adding familiar rivals narrows or erases A’s lead. The data do not establish a discovery win for C on any mixed list.

## What changed?

Keep the answer and four rivals fixed. Replace the other five rivals with choices from the opposite group. Each mixed list contains five familiar and five unfamiliar choices including the answer. Higher mean reciprocal rank (MRR) means the right item tends to rank nearer first. The last column measures how much C gained relative to A, with pointwise 95% intervals.

|Answer and dataset|Events|All from answer group A / C|Mixed A / C|Change in C minus A|
|---|---:|---:|---:|---:|
|New · Wikipedia|874|.496 / .395|.376 / .390|+.114 [.099, .132]|
|New · UCI|2,182|.482 / .384|.376 / .379|+.101 [.091, .112]|
|New · Amazon|574,527|.685 / .231|.446 / .312|+.319 [.318, .319]|
|Return · Wikipedia|3,356|.689 / .682|.748 / .681|−.059 [−.072, −.047]|
|Return · UCI|5,435|.475 / .501|.532 / .500|−.058 [−.065, −.050]|
|Return · Amazon|822|.404 / .444|.534 / .259|−.316 [−.331, −.302]|

The shift has the same direction across all three seeds per outcome and dataset. Giving each user equal weight and excluding globally new answers also preserve the direction. On Wikipedia and UCI discoveries, C gained ground mainly because A fell. Mixed C minus A was +.014 [−.002, .029] and +.003 [−.010, .017] respectively. On Amazon C improved but remained behind by .135. This qualifies the earlier result when only the answer was unfamiliar.

On returns, A led on every mixed list on average. UCI and Amazon switched from a C lead on all familiar choices to an A lead on mixed choices. The initial Amazon lead reversed in one seed. Wikipedia’s all-familiar difference was inconclusive. Cohorts differ from the earlier variable-length comparisons.

## Is C just choosing unfamiliar items?

A uniform boost to unfamiliar scores cannot reorder ten unfamiliar items. A and C differ there, so a group boost alone cannot reproduce their full ranking behavior. The experiment does not identify why training produced those differences.

An independent reviewer challenged the shortcut baseline. Putting unfamiliar choices first and randomly ordering each group gives expected MRR .457 on discoveries and .129 on returns (average reciprocal ranks for positions 1–5 and 6–10). This beats C on mixed discoveries everywhere and loses to C on returns everywhere. Tying each group instead gives .333 and .125 under the midrank convention. These are distinct baselines. On Amazon C also trails random ordering among ten unfamiliar products (.231 versus .293) and trails popularity on both mixed outcomes.

Putting unfamiliar options first while preserving A’s within-group order scores .648, .648 and .810 on discoveries in Wikipedia, UCI and Amazon order, but only .152, .140 and .139 on returns. This rule never sees the answer. The next question is whether a less extreme adjustment chosen on validation data can improve the tradeoff. The [training intervention](../training-intervention.md) must hold training examples fixed to isolate training emphasis. These A/C comparisons cannot isolate the effect of elapsed time.

## Evidence and limits

[Wikipedia](wiki-swap.csv) · [UCI](uci-swap.csv) · [Amazon](review-swap.csv) · [Protocol](../phase-3-research-guide.md)

Jobs 5026908 and 5026909 passed five tasks, replay checks, pilot parity, chunk integrity and expected event counts. The reviewer independently checked aggregate directions and coverage. Individual full-run lists remain on Athene. Eligible users have enough history to form both lists. The swap can change popularity and recency too. Results cover one architecture, selected events, 20 draws and three fitted seeds. Wikipedia reused cached scores. UCI and Amazon used fresh GPU scoring. The intervals resample users 10,000 times, retaining paired conditions, with fixed draws and models. They do not measure uncertainty across new training runs.

Reproduce the paired intervals locally with `.venv/bin/python -m scripts.swap_intervals reports/swap/swap-full-PftY2TkG/summary.npz`. The compact summary SHA-256 is `0b84ee16c0aa8196370599ca0437e00ef36134846ec8d1932dcc6348280f2514`. All 224 UCI and Amazon summary rows agree with the original transfer to CSV precision. Keep Phase 3 open for independent list checks, time controls and architecture replication.
