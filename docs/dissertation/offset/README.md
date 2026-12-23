# Can a small penalty replace retraining?

This exploratory follow-up uses the [controlled ten-choice lists](../phase-3/controlled.md). For example, a familiar option scored 2.1 and an unfamiliar option scored 2.0. Subtracting 0.2 from all familiar options moves the unfamiliar one ahead. The same rule applies whatever the user actually chooses. It cannot change the order within either group.

## Wikipedia

|Explicit time|Outcome|Original|Adjusted|Trained against familiar rivals|
|---|---|---:|---:|---:|
|On (A versus C)|Discovery|.3734|.3985|.3855|
|On|Return|.7475|.7415|.6809|
|Off (B versus D)|Discovery|.3195|.3442|.2979|
|Off|Return|.6002|.5898|.4665|

With time, the discovery gain was .0251 [.0226, .0279] and return loss .0060 [.0047, .0076]. Adjusted A minus C on discovery was .0131 [−.0031, .0300] and negative in one seed. On returns it was .0606 [.0441, .0754]. The difference in discovery performance remains unresolved. An independent reviewer confirmed the event mix matters. Among 867 discoveries and 3,356 returns the net gain was only .00037 and negative in one seed. Without explicit time, net MRR fell .00321. B lost .01042 on returns, exceeding the validation budget on test.

The experiment measures tradeoffs on an already inspected Wikipedia test set. It does not establish equivalent rankings, overall improvement or a replacement for the controlled [weighted training study](../training-intervention.md). Restriction to globally previously observed answers excludes seven Wikipedia discoveries from the earlier comparison. Seed 2 used a different training validation implementation. The validation scoring here used fresh pooled rival queries and test used archived CPU scores. Unadjusted A/C replay reproduced earlier mixed means per seed before filtering.

## Rule fixed for the UCI and Amazon follow-up

On 128 known discoveries and 128 returns sampled separately from validation, maximize mean discovery MRR across three seeds subject to at most .010 absolute mean return MRR loss versus zero. This is an exploratory tolerance chosen for this pilot. Try 0, .01, .025, .05, .1, .2, .4, .8, 1.6 and 3.2 raw logit units in order, breaking ties toward the smallest. Fit one penalty per dataset and encoder setting. Both Wikipedia settings selected .2. Only validation enters the rule. All ten test points are descriptive. Use 20 paired draws, exact midrank ties, strict prior history and globally observed answers. Report per-seed, event and equal-user results with 10,000 paired user resamples. Pointwise intervals condition on the fitted models, draws and selected penalty and omit tuning uncertainty.

UCI includes all 2,033 eligible known discoveries and 5,435 returns. Amazon uses a uniform sample of 2,048 of 563,118 known discoveries and all 822 eligible returns to bound computation. Interpret Amazon separately by outcome. Its sample mix cannot estimate overall MRR without reweighting. Require the 100-event GPU replay to match for every checkpoint. No training jobs are involved.

[Wikipedia estimates](wiki.csv) · [Validation and test curves](wiki-curve.csv)

From the repository root with the local data, checkpoint paths and archived scores, run these commands.

```bash
.venv/bin/python -m scripts.offset_study
.venv/bin/python -m scripts.offset_wiki
.venv/bin/python -m scripts.offset_report wiki
bash scripts/submit_offsets.sh
```

The final command submits one GPU job per remaining dataset. Each writes its own report under docs/dissertation/offset in the fresh Athene batch directory and prints OFFSET PASS after scoring and analysis.
