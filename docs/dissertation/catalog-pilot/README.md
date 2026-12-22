# Can a biased shortlist help estimate a full ranking gap?

[Dissertation direction](../research-direction.md) · [Every comparison](audit.csv) · [Replay script](../../../scripts/catalog_pilot.py) · [Input identities](../phase-2/inputs.csv)

**Exploratory Wikipedia replay, 22 December 2026.** The comparison uses already inspected CPU predictions. The shortlist, budget and hypotheses were developed with access to this stream. No GPU run, fresh training, deployment test or timing result is implied.

## Read the result

A and B use unfamiliar training alternatives. C and D use familiar ones. A and C enable the explicit time encoder. Each cell averages three seeds. All signs below refer to the first letter minus the second. Positive favors the first model. The first two numeric columns are gaps. The rest are root mean squared errors of estimates of the full gap, where smaller is better.

|Pair|Raw recent 32 gap|Full gap|Uniform audit|Stratified audit|Recent 32 + correction|
|---|---:|---:|---:|---:|---:|
|C−A|−.2007|−.1621|.00504|.00488|.00234|
|A−B|−.0761|+.2028|.00768|.00752|.00598|
|C−D|+.0143|+.2521|.00702|.00681|.00555|
|D−B|−.2910|−.2114|.00593|.00560|.00774|
|A−D|+.2150|+.4141|.00788|.00741|.00605|
|C−B|−.2768|+.0407|.00787|.00767|.00601|

The shortlist by itself reverses A−B and C−B. The correction uses a sample of complete rankings. For C−A it cuts error by 53.7% relative to uniform. For D−B it increases error by 30.5%. None of these estimates measures the probability of picking a better model in production.

## Reproduce

From the repository root with the original local data, 12 validated runs, event artifacts and SQLite caches in place, run

```bash
.venv/bin/python -m scripts.catalog_budget
.venv/bin/python -m scripts.catalog_pilot
.venv/bin/python -m unittest discover -s tests -p test_catalog_pilot.py
```

The code checks the Phase 2 input table, reconstructs TGB lists, verifies full-list reciprocal ranks and recomputes eligibility. Generated intermediates stay under ignored reports/catalog-audit. The audit CSV is the durable summary. The 23,621 chronological test edits include 16 where the answer was globally new. The remaining 23,605 have 994.80 eligible destinations on average including the answer. Use all prior destinations except simultaneous positives other than the answer. Midrank ties. Every restricted list comes from the same cached scores. This isolates the evaluation rule conditional on those scores.

## What the numbers mean

For event i let Yᵢ be the difference in full reciprocal ranks, averaged over matched seeds. Zᵢ is the same difference restricted to the answer and a shortlist. Draw m of N events uniformly without replacement. Compute

```text
estimated gap = mean(Z across all events) + mean(Y − Z on sampled events)
squared RMSE  = (1/m − 1/N) × sample_variance(Y − Z across all N events)
```

The sample mean of the corrections has expectation equal to the full correction. Adding the cheap mean therefore recovers the target in expectation. The second line follows from sampling without replacement and uses denominator N−1 in the variance. The census lets us calculate expected error over every possible sample without drawing one. A live audit has to estimate variance from sampled residuals. Uncertainty here concerns which events get checked on a fixed stream, not whether these models generalize.

**Cost.** Let F be total full candidate scores per model and seed and P the corresponding proxy scores. Include the answer. Reuse scores on audited events. For budget fraction b set m to the floor of (bF−P) divided by the mean remaining event cost (F−P)/N. This is an expected budget. The pilot uses b = .10. At the same budget, uniform checks 2,360 events in full. Recent 32 scores 33 candidates on every row and completes 1,631 rows. Multiply both workloads by six for a paired three-seed comparison. This ignores wall time, retrieval, batching, cache setup and calibration. No claim of speedup follows.

**Break-even test.** Write m₀ for the uniform audit size. The corrected design wins on squared error exactly when

```text
(1/m − 1/N) × Var(Y − Z) < (1/m₀ − 1/N) × Var(Y).
```

Ignoring integer rounding with cost fraction c = P/F, the residual variance must fall below (1−c/b) times the original variance for 0 < c < b < 1. This is a comparison of paired errors. An individual model's rank can only worsen when adding rivals, but the difference between two models can move either way. A shortlist need not be unbiased to help. A constant offset in Z disappears under correction.

**Controls.** Uniform uses no shortlist. Stratified checks floor(10% of rows) within each return-status and familiar-alternative-count group, with bins 0, 1–4, 5–19 and 20+. Sum variances weighted by squared stratum shares. Empty proxy gaps are intentional for these controls. Own uses all eligible familiar alternatives, including empty sets where both models rank the answer first. Recent 32 takes distinct globally most recently edited eligible alternatives. Popular 32 orders by prior edit count. Ties use ascending ID. Union merges own and recent 32. Random 32 uses a fixed uniform sample per event. Shuffled 32 permutes last activity times within ten equal-sized prior count groups, with one permutation per timestamp. This preserves coarse popularity while breaking fine timing. Randomized proxy results condition on one draw, so replicate over independent assignments before inferring a mechanism.
