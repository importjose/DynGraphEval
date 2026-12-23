# UCI messages · first results

22 December 2026. [Verified jobs](verified.txt) 5019601–12. The four TGAT conditions vary training alternatives and explicit time. [Three-seed means](models.csv) use rounded cluster scores. All comparisons below are exploratory.

**Who wins on the official lists?** On 8,976 events, ranking by the sender’s last contact time with each recipient scores .5182 MRR. Global last activity scores .2175, A .1223, a rule tying all familiar recipients first .1084, C .0397, global frequency .0363, D .0029 and B .0023. Time helps each TGAT variant on every seed. This is an aggregate comparison. The official task uses 1,000 rivals and midrank ties. A random permutation has expected MRR about .00748, above both zero-time models. Audit padding, score ties and rank distributions before attributing the difference solely to elapsed time.

**Why does recency look strong?** There were 6,399 returns and 2,577 discoveries from 535 senders. Personal recency scores .7261 on returns and .00194 on discoveries because unseen recipients tie behind familiar contacts. See [official baselines](official.csv). Among 6,311 returns with familiar rivals, using only those rivals, recency scores .6516 versus .3318 for personal frequency. The paired 95% sender bootstrap interval for the difference is [.292, .350]. [Familiar-only table](familiar.csv) also shows 3,976 eligible returns would be mislabeled if history stopped at the test boundary. Use chronological labels.

**Can history anticipate a return?** A separate logistic predictor trained on 41,884 events without seeing candidates reduced squared probability error from .20785 with the training rate to .18681. The paired difference intervals exclude zero for both event and sender weights. This meets the planned gate to investigate a switch. It does not demonstrate a ranking benefit. The validation F1 threshold flags 8,296 of 8,976 events, so check calibration and the cost of missing discoveries. [Results](decision.csv), [intervals](intervals.csv), [calibration](calibration.csv). Edit means message and editor means sender.

Reproduce with `.venv/bin/python -m scripts.uci_analysis` and the staged UCI data. Group simultaneous events before updating histories. Bootstrap senders 10,000 times with seed 2026. The official TGB evaluator independently reproduced the personal recency score. Run `bash scripts/uci_ranks.sh` from the local checkout with Athene access to retrieve compressed ranks only. Official and online results have different eligibility. The new within-unfamiliar experiment requires additional candidate scores.

## Paired neural comparisons · 23 December 2026

[Matched results](paired.csv) restrict both protocols to messages with a familiar rival, dropping 99 discoveries and 88 returns from the official averages. Higher MRR is better. Each comparison uses the same messages and paired seeds 0–2. Official lists have 1,000 rivals. Online lists use eligible prior contacts only. Compare models within a column.

|Outcome|Messages|A official|C official|A online|C online|Online C minus A, 95% interval|
|---|---:|---:|---:|---:|---:|---:|
|Discovery|2,478|.01844|.00618|.24525|.29021|+.04496 [.03368, .05803]|
|Return|6,311|.16258|.05210|.35858|.37073|+.01215 [.00330, .02228]|

Both reversals hold in all three seeds and with equal sender weighting. The paired changes in C minus A are +.05722 [.04591, .07009] and +.12263 [.10666, .13742], respectively. On discoveries the extra time benefit for familiar training, (C−D)−(A−B), changes from −.01277 to +.03245. On online returns the interaction interval includes zero. The original plan’s expectation that C trails A on online returns fails here, unlike Wikipedia. Personal recency still beats C by .28091 [.25316, .31120] on those returns.

On online discoveries the answer is the only unfamiliar option. A rule that always puts unfamiliar recipients first would be perfect on that slice. These results do not establish which model picks the right stranger among strangers. List length and composition both change. Next score the controlled lists from the Phase 3 guide.

Run `bash scripts/uci_ranks.sh` then `.venv/bin/python -m scripts.uci_paired`. Reconstruct strict prior labels before committing each timestamp. Use 10,000 paired sender bootstrap resamples (seed 2026), pointwise percentile intervals conditional on these models. Sender weighting averages within each sender and outcome before averaging senders.
