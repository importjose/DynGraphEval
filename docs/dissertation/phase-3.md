# Phase 3 · Amazon, Wikipedia and UCI

[Full controlled comparison across all three datasets](phase-3/controlled.md) · A leads on all-unfamiliar discoveries and mixed returns across all three datasets.

23 December 2026 · [Comparison plan](phase-3-plan.md) recorded in bb4717c before inspecting Reviews scores. [Issue 17](https://github.com/importjose/DynGraphEval/issues/17) remains open.

[Independent challenge and fixed-length Wikipedia results](phase-3/adversarial-review.md) · The gap changed, but the mixed discovery winner remains uncertain. Our predicted A lead on familiar-list returns failed on average on Amazon and UCI.

## Does changing the alternatives still change the winner?

On first interactions, A wins with the official choices and C wins when every rival is familiar. This happens on Amazon, [Wikipedia](../WIKI_RESEARCH_FINDINGS.md) and [UCI](phase-3/uci/README.md). A trained against unfamiliar rivals and C against familiar rivals. Both use time encoding.

### Amazon · 23 December

All 12 [run summaries](phase-3/reviews.csv) agree with reconstructed scores, including replacements 5019596 and 5019597. We compare the same 686,754 eligible events out of 728,919 test reviews. Higher mean reciprocal rank means the correct product ranks closer to first. Each event counts equally and scores average three seeds.

|Review type|Choices|A|C|C minus A (95% interval)|
|---|---|---:|---:|---:|
|First, 685,560|Official|.0423|.0202|−.0220 [−.0221, −.0220]|
|First|Familiar rivals|.3728|.4812|+.1085 [.1074, .1095]|
|Repeat, 1,194|Official|.0449|.0180|−.0269 [−.0278, −.0259]|
|Repeat|Familiar rivals|.3337|.3575|+.0238 [.0036, .0436]|

[Paired results](phase-3/review-paired.csv) include equal-user estimates and individual seeds. Pointwise intervals resample users together across conditions 10,000 times, holding trained models fixed. C lost to A in one seed on repeats with familiar rivals. Ranking products by most recent interaction scored .392 there, beating both averages.

Across **all** official reviews, enabling time encoding helped with unfamiliar training rivals (A .0421 vs B .0380) and hurt with familiar training rivals (C .0202 vs D .0233) in every seed. This is evidence that the training choices matter when measuring the benefit of time encoding.

For a first review, choosing the only unfamiliar product would score perfectly against familiar rivals. List lengths also vary. Next, rescore the same events with fixed-size lists, varying the mix of familiar and unfamiliar rivals and including an all-unfamiliar test. This directly tests whether C can pick the right new product among several new products.

With the ten earlier summaries in place, run `.venv/bin/python -m scripts.fetch_review` from the repo with Athene access, then `.venv/bin/python -m scripts.review_paired` with local processed data. Compact archive SHA-256 was `8a40d66b07ac799cd9c907726d996be6421302f0d8558d5a7cf1196e0ee09df3`.

## Background checks · 22 December (historical)

## What does a return mean?

The [evaluator](../../evaluate/evaluator.py) groups scores by whether the pair existed before test, even when the list updates online. Reconstructing strict prior history adds 508 eligible Reviews repeats to the 686 reported, giving 1,194 repeats and 685,560 first-time pairs. This matters for the rare repeat group. Do not compare its reported neural scores with strict-history slices directly.

## Does recent history help on returns?

[Baseline table](phase-3/baselines.csv) uses strict prior history for labels and rankings, excluding simultaneous positives. Recency orders by last interaction, frequency by the source's own count and popularity by global count. Exact ties use midrank. These event-weighted estimates include all eligible familiar alternatives up to 999. RF and RP columns give 95% paired source bootstrap intervals for recency minus frequency and popularity (10,000 resamples, seed 2026). The table also includes equal-source results.

|Eligible repeats|Events|Recency|Frequency|Popularity|Recency minus frequency interval|
|---|---:|---:|---:|---:|---:|
|Wikipedia|13,881|.872|.660|.486|[.175, .250]|
|Wikipedia grouped by day|11,298|.739|.702|.501|[−.003, .075]|
|Reviews|1,194|.392|.194|.369|[.175, .220]|

Recency beats personal frequency on both native streams. Against popularity the Reviews gap is uncertain [−.005, .050], including when restricted to 4–9 alternatives [−.073, .035]. Daily grouping weakens the Wikipedia frequency contrast. We retained the original test rows and withheld all same-day history, changing both labels and eligibility. This sensitivity check cannot isolate timestamp precision alone.

The original summary can be reproduced with `.venv/bin/python -m scripts.phase_three` and `make test`. See the update above for paired results.

## Can a history-only predictor identify rare Amazon returns?

**Only weakly at the tested threshold.** A return means another review by the same user of the same product. This measures recorded reviews, not purchases. We refit the [Phase 2 features](../../scripts/phase_two.py) on 3,413,837 training events, selected the highest cutoff maximizing event F1 on 730,784 validation events, then evaluated once on 728,919 later events from 192,211 users. All same-day destinations stay hidden until that day ends. Models see prior counts, repeat rates, time since previous activity and cold-start status. No candidate information enters the predictor.

[Event-weighted results](phase-3/decision.csv) on 1,215 returns follow. Average precision measures ranking quality across thresholds. Brier error measures probability accuracy and lower is better.

|Method|Average precision|Brier error|
|---|---:|---:|
|Training repeat fraction|.001667|.00166416|
|Running global fraction|.001808|.00166413|
|User history fraction|.002693|.00175819|
|Logistic regression|.004740|.00166325|

At the 1.433% probability cutoff the model flagged 1,399 events. Only 20 were repeats (1.43% precision, 1.65% recall). The ranking signal is real in this sample, but the predictor missed 1,195 repeats. [Calibration](phase-3/calibration.csv) shows overprediction overall, averaging .228% against .167% observed. Excluding events without prior user history left average precision at .004740.

[Paired user bootstrap](phase-3/decision_intervals.csv) with 10,000 draws, seed 2026, gives a logistic minus training-rate Brier difference of −0.91 per million [−2.30, +0.75] per event and +0.24 [−1.04, +2.23] per equally weighted user. Neither establishes an improvement. Intervals condition on this fitted model and split. In the CSV, edit means event and editor means user. Flags and found are raw counts. The running global rule flags nothing at its validation cutoff, so its precision is undefined.

**Decision.** Keep a simple base-rate comparison in Phase 4. The large Wikipedia probability improvement did not carry over clearly. Test any switching rule against separate specialist rankings and a fixed mixture before relying on it.

## Which data should come next?

[Strict-history coverage](phase-3/support.csv) uses TGB chronological splits and keeps timestamp groups intact. The five-way lists need four other destinations of the same type. Combined lists require five familiar and five unfamiliar including the answer. Unfamiliar alternatives must have appeared globally before the timestamp. We exclude every simultaneous positive. Counts indicate possible lists before checking model score coverage.

|Dataset|Validation repeat share|Test repeat share|Eligible combined returns / discoveries on test|
|---|---:|---:|---:|
|Reviews|0.17%|0.17%|1,133 / 574,527|
|Comment|18.21%|17.66%|1,128,744 / 5,149,485|
|UCI|62.73%|71.29%|5,994 / 2,182|
|Coin|86.20%|87.86%|2,288,052 / 283,290|
|Wikipedia|90.82%|89.23%|7,369 / 874|

**Use tgbl-uci as the third dataset.** It falls between Reviews and Wikipedia on validation recurrence and has 59,835 events. See the [launch guide](uci-jobs.md) and [prospective amendment](https://github.com/importjose/DynGraphEval/issues/17#issuecomment-7964778812).

**Original selection, superseded.** Coin passed the literal intermediate-rate screen, but its validation share was only 4.62 percentage points below Wikipedia. We extended screening to Comment for better separation. This choice was made using validation recurrence and coverage before new candidate-dataset model comparisons. Both candidates exceed 100 events and 30 sources per outcome. Comment remains discovery-heavy. Its 44,314,507 events warrant a resource pilot before full training. Minimum timestamp increments are one raw unit on Comment, Coin and Wikipedia versus 86,400 on Reviews.

## What can be reused?

[Inventory](phase-3/artifacts.csv) covers all 12 runs. Compact ranks support relabeling. Checkpoints and dense candidate scores were excluded from the transfer. Verify checkpoint hashes before rescoring new candidate lists.

For TGN, first pilot one validation slice with intact timestamp groups. Check state updates, shared training masks, sampler policies, seed and event alignment against TGAT before scaling. This screen does not establish architecture replication.

### Reproduce the additional checks

Use the Phase 2 environment and the original Reviews metadata snapshot. The following downloads only the compressed edge members from the public TGB archives. The [screening script](../../scripts/phase_three_support.py) checks lengths and CRCs and expands CSVs under ignored data/phase3. UCI uses the official package.

```sh
mkdir -p data/phase3
base=https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb
curl -fL -r 0-743037069 "$base/tgbl-coin-v2.zip" -o data/phase3/coin.member
curl -fL -r 0-552068963 "$base/tgbl-comment.zip" -o data/phase3/comment.member
DATA_DIR="$PWD/data" bash hpc/prefetch.sh tgbl-uci
.venv/bin/python -m scripts.phase_three_support
.venv/bin/python -m scripts.phase_three_reviews
make test
```

The compressed member SHA256 values are `d1ec907333cb1568c1d04027335befea8b455e8c573b5cad8363c1718953bd56` (Coin) and `ec7deaf88274d5c0aa2ba275ebdd7120a9ed46f2c327620700e69645d7a63ba2` (Comment).

## Separate simulated review · 22 December 2026

An independent Codex AI reviewer examined [revision 54adb1f](https://github.com/importjose/DynGraphEval/commit/54adb1f9f01dcba76808e3fa9d475a6efb6ceb27). This review covers the interim evidence only. The reviewer independently reconstructed the six Amazon predictors using cumulative user-day counts through the previous day, defined repeats by first user-product timestamp and refit the model. The validation threshold, average precision, Brier error and 20 true positives reproduced.

**Could duplicate records inflate detection?** We reran the [Amazon check](phase-3/review_check.csv) holding predictions, histories and cutoff fixed. Keeping one test row per user, product and day left 720,634 events, 1,188 repeats and 19 correct among 1,387 flags. Average precision fell from .004740 to .004604. The original 20 correct flags covered 13 distinct users, and all 13 remained. The model still missed most repeats. This sensitivity check does not address duplicates in training. First-timestamp labels agreed on every event. Of 519 repeat events whose pair first appeared during test, 508 qualified for online ranking.

**Do self-interactions explain Comment's repeat rate?** The reviewer counted repeated self-interactions separately. We [recomputed directed pair labels](../../scripts/phase_three_comment_check.py) from first timestamps and matched the original totals. [Removing self-interactions](phase-3/comment_check.csv) reduced validation recurrence from 18.21% to 17.11% and test recurrence from 17.66% to 16.61%. This supported the original Comment selection. Run `.venv/bin/python -m scripts.phase_three_comment_check` after the coverage audit to reproduce this check.

No material discrepancy remained in the December 22 checks. The December 23 update supersedes the pending replacement status. Controlled rescoring, architecture comparisons and final review remain open.
