# Phase 2 · Can we tell three prediction skills apart?

22 December 2026 · [Issue 16](https://github.com/importjose/DynGraphEval/issues/16) · [Phase 1](phase-1.md)

Suppose Alex has edited Dogs and Cats. Can we predict a return before seeing any choices? If Alex returns, which familiar page wins? If Alex tries something new, can we pick Elephants from five new pages?

**Keep these tests separate.** Recency led on returns. A was best at selecting a new page from unfamiliar choices. C's advantage on some mixed lists depends on the metric. A separate history model could predict returns before seeing the choices. This says nothing directly about whether A or C learned that decision.

## Which page?

[Ranking results](phase-2/ranking.csv) use the same saved TGAT models as Phase 1. A trained against unfamiliar alternatives and C against familiar ones. Higher mean reciprocal rank (MRR) means the answer tends to be nearer the top. The last column gives the share of edits where the answer ranked first.

|Choices including the answer|Edits|Recency MRR|A MRR|C MRR|A / C first|
|---|---:|---:|---:|---:|---:|
|Five familiar, return|7,369|.8875|.8207|.8059|71.6% / 69.8%|
|Five unfamiliar, discovery|2,544|.3333|.6480|.5275|44.0% / 31.0%|
|Five of each, both outcomes|8,243|.8066|.7494|.6938|63.7% / 58.7%|

Giving each editor equal weight within each test, the same rows give recency/A/C MRR of .8226/.7470/.7325, .3333/.6532/.5286 and .6137/.6084/.5564. The last recency–A gap is small. [Full results](phase-2/ranking.csv) include Hits@1 and Hits@3, global prior page frequency and expected random permutation scores. Exact ties get midrank, including at hit cutoffs. Recency ties every unfamiliar page at rank three in discovery. Its nominal 100% Hits@3 is a tie artifact.

[Coverage](phase-2/coverage.csv) limits the comparison. Of 23,621 test edits by 2,776 editors, only 7,369 of 21,077 repeats had four other familiar pages. All 2,544 first-time edits qualified for discovery. The combined test covered just 34.9% of edits and 504 editors. Its 7,369 returns greatly outnumbered its 874 discoveries.

**Same 874 discoveries, different competition.** Among five unfamiliar pages, C minus A was −.1104 MRR [−.1354, −.0876]. Adding five familiar pages to the same choices moved the gap to +.0145 [−.0020, +.0307]. C now placed the answer first more often, 21.3% versus 18.0%, a difference of 3.26 percentage points [1.48, 5.11]. The top-three gap was inconclusive. [Matched rows](phase-2/ranking.csv) isolate the sample, but adding pages changes both length and composition.

## Will the editor return?

A logistic regression fitted on training events uses the prior global and editor repeat rates, log counts of edits and distinct pages, log time since last edit and a new-editor indicator. Counts and gaps use log(1+x). The global rate adds one example per outcome and supplies the fallback for new editors. History updates after each timestamp, including during validation and test. The predictor receives no candidate information.

[All test edits](phase-2/decision.csv) are scored. Average precision (AP) summarizes precision across recall levels, higher is better. Brier is mean squared probability error, lower is better.

|Weight|Actual repeats|Training-rate AP / Brier|Editor-rate AP / Brier|Logistic AP / Brier|
|---|---:|---:|---:|---:|
|Edit|89.2%|.892 / .096|.980 / .097|.993 / .042|
|Editor|57.1%|.571 / .339|.752 / .339|.958 / .086|

At [90% recall](phase-2/pr.csv), edit-weighted precision was 98.3%. These thresholds describe the test curve. Among 22,721 edits from 2,226 editors with prior history, logistic Brier was .044 versus .070 for the training rate. The gain survives removing obvious first visits. [Calibration](phase-2/calibration.csv) varies. In the 70–80% bin the model predicted 75.5% and observed 74.7% across 576 edits. In the 30–40% bin it predicted 34.9% and observed 45.8% across 321 edits. These probability comparisons are descriptive, without uncertainty intervals.

## Shortcut checks and separate review

[Count and order probes](phase-2/shortcuts.csv) use balanced accuracy, the average of repeat and discovery recall. Adding the answer to five negatives of each kind leaks its group perfectly. Including the answer in the five-per-group quota reduced the count rule to 50%. Guessing from the first shuffled page scored 50.06%. [Answer positions](phase-2/positions.csv) are near 10% each. The shuffle covers all ten slots before extracting comparisons. [Tests](../../tests/test_phase_two.py) perturb simultaneous and future destinations, reject broken counts and verify ranks by hand. [Candidate construction](../../scripts/wiki_candidates.py) excludes every simultaneous positive and updates history after the group.

**Independent simulated Codex reviewer, 22 December 2026.** Could globally unseen answers give A an easy discovery shortcut? The reviewer reconstructed first timestamps from the raw processed stream. We [reran that check](../../scripts/phase_two_audit.py). All [203,520 sampled alternatives](phase-2/audit.csv) had appeared globally and had no earlier or simultaneous edit by this editor. Sixteen answers were globally new. Each five-page MRR gap is bounded by ±.8. Even assigning those 16 the largest possible advantage for A and removing them leaves A ahead by at least .1161 per edit. The full discovery gap C − A was −.1204 [−.1325, −.1087]. Restrict the claim to sampled unfamiliar choices. Page identity and popularity may still help, and these checks do not establish an understanding of editor intent.

## Reproduction

[Code revision 6e4925f](https://github.com/importjose/DynGraphEval/commit/6e4925f827943773697f8f596f979694d6bbc65a) uses the local tgbl-wiki chronological split of 110,232 training, 23,621 validation and 23,621 test edits. Use the project environment with scikit-learn 1.9.1 and the [12 saved runs, mask and artifact hashes](phase-2/inputs.csv). The processed stream, checkpoints, per-event artifacts and CPU caches under data/ are outside Git.

```sh
.venv/bin/python -m scripts.phase_two
.venv/bin/python -m scripts.phase_two_audit
make test
```

[Evaluation code](../../scripts/phase_two.py) averages metrics over seeds 0–2 and 20 uniform draws without replacement within each list. Familiar sampling uses seed 16, unfamiliar sampling uses seeds 0–19 keyed by event and family, and order uses 150. The same four alternatives carry over to the combined list. Candidate archive reports/phase2/candidates.npz SHA256 is `b3e28fc1d8a53f0a90fb499671336ba6795c746716d0ac00796cbcda6ad51aeb`. Ranking intervals are pointwise 95% percentile intervals from 10,000 paired editor resamples, seed 2026, conditional on the fitted models and draws. They exclude retraining uncertainty and shared-page dependence across editors.
