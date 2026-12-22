# Phase 3 · Interim Wikipedia and Amazon results

22 December 2026 · [Comparison plan](phase-3-plan.md) recorded in bb4717c before inspecting Reviews scores. [Issue 17](https://github.com/importjose/DynGraphEval/issues/17) remains open.

## Does changing the alternatives still change the winner?

Yes for both available TGAT pairs, provisionally. These are reported event-weighted mean reciprocal ranks on the same nominal online-eligible population (686,754 of 728,919 Reviews test events). [Run inventory, metrics and file hashes](phase-3/reviews.csv) include frozen histories and B/D controls. Higher is better.

|Seed|A official matched|C official matched|A familiar online|C familiar online|
|---|---:|---:|---:|---:|
|1|.0416|.0207|.3668|.4823|
|2|.0417|.0205|.3658|.4817|

A trained against unfamiliar alternatives and C against familiar ones. Compare methods within each protocol. Official and familiar lists differ in length and composition. These aggregate files cannot establish which model finds the right page among unfamiliar choices. Ten successful runs share the processed data fingerprint and training mask. The transferred manifests for 5015623 and 5015624 say running, with empty status files and no metrics. Scheduler outcomes remain unknown. We lack event-level pairing, intervals and the third A/C seed.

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

Run `.venv/bin/python -m scripts.phase_three` and `make test` with local processed TGB streams and the 12 selected run directories. Missing metrics remain blank. Pending work includes scheduler verification, strict event comparisons, third dataset, TGN, controlled lists and separate review.
