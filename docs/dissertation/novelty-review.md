# Novelty review and adversarial decisions

**Current decision** · [One dissertation question, evidence and stopping rules](research-decision.md). Use this for scope and sequencing.

22 December 2026 · [Main roadmap](roadmap.md) · [Training study](training-intervention.md) · [Efficiency study](research-direction.md)

## Verdict

**Proceed with a narrow empirical study of temporal learning.** The original idea that rankings depend on the evaluation choices is already public. The more interesting unresolved issue is when training changes the order of destinations even after we account for the expected preference for familiar or unfamiliar destinations.

I found no exact precedent in the papers screened for the following experiment. Show each model identical positive and negative examples, vary only how much the familiar negative counts, predict the change under an ideal scoring rule, and test which within-group rankings change anyway as we remove or retain elapsed-time inputs. If the rankings move, test whether supplying the predicted adjustment during training reduces that movement.

The novelty would be an explanation of **where the expected adjustment succeeds or fails and why that matters for temporal models**. Simply combining known techniques in a new grid would make a weak contribution. Novelty remains provisional. A negative search cannot certify that no related paper exists.

## Closest work and what it rules out

|Work examined|What overlaps|Consequence for our claim|
|---|---|---|
|[Yu & Ha, Back to All-Entity Ranking, 2026 preprint](https://arxiv.org/pdf/2607.27861), especially Tables I–II and V–XI|Crosses repeated/new positives with seen/unseen rivals, tests membership, full-catalog rankings, ablation reversals and BCE versus BPR.|This is the closest evaluation precedent. Reproduce its membership comparisons as controls. Its primary training uses a uniform negative. Our manipulation changes the penalty on matched examples within one loss.|
|[Jiang et al., ATNSF, IJCAI 2026](https://ijcai.org/proceedings/2026/0302.pdf#page=7), Figs. 3–4|Studies a historical/random training mix, including a sweep of proportions on UCI, and changes in the training loss.|Varying the mixture is already done. We hold the sampled pair fixed and test a quantitative prediction of within-group invariance.|
|[Zhang et al., SNAM, 2026 preprint](https://arxiv.org/pdf/2610.04869), equations 2 and 5, Table 3|Derives sampler-dependent optimal logits and compares hybrid negative training against a post-training activity correction.|No priority claim for score correction versus retraining. A source-only addition is constant within one source-time query. Our candidate-specific familiarity adjustment can change the order between groups. We test what it cannot change.|
|[ENS](https://doi.org/10.1016/j.neunet.2024.106175) and [CurNM](https://arxiv.org/abs/2407.17070)|Historical hard negatives, adaptive selection and temporal curricula. CurNM includes source-specific historical neighbors.|Historical and adaptive training are established. Fix exposure and the loss mask to isolate the weighting effect.|
|[Temporal Activity-Normalized Sampling](https://doi.org/10.1109/ACCESS.2026.3755715), abstract reviewed via [OpenAlex](https://openalex.org/W7236631720)|Contrasts activity-weighted and uniform historical pools with a BCE argument and paired experiments.|Do not claim a new correction for destination frequency. Use unique destinations and audit whether differing popularity distributions explain the effect. Obtain full text before publication.|
|[Counterfactual temporal evaluation](https://proceedings.mlr.press/v296/rahman25a.html) and [nearest-neighbor negatives](https://arxiv.org/abs/2402.09239)|Distorted time controls and training against difficult negatives have precedents.|Use as falsification tests. Neither is the main novelty claim.|
|[Yang et al.](https://arxiv.org/abs/2005.09863), [Menon et al.](https://arxiv.org/abs/2007.07314), [Rawat et al.](https://proceedings.mlr.press/v139/rawat21a.html)|Optimal scores depend on negative distributions. Adjustments during and after training and changes to sampling versus losses have precedents.|The mathematical prediction and adjustment techniques are baselines. Actual departures in temporal models are the question.|
|[RepeatNet](https://arxiv.org/abs/1812.02646), [repeat-bias-aware recommendation](https://arxiv.org/abs/2501.06362) and [TAMI](https://arxiv.org/abs/2510.23577)|Repeat and exploration models, repeat preference and temporal link history are already topics of study.|Do not pitch two ranking heads, repeat-aware reranking or using time as an invention.|
|[What Do Temporal Graph Learning Models Learn?](https://arxiv.org/abs/2510.09416) and [global dynamics in TGB](https://arxiv.org/abs/2309.15730)|Tests of recency learning, simple recent-popularity predictors and temporal negative sampling.|A time gain may reflect global activity. Include matched activity controls, an input control and simple baselines.|

**Direction B has a higher bar.** [Sampled metrics](https://research.google/pubs/on-sampled-metrics-for-item-recommendation/), [temporal evaluation pitfalls](https://arxiv.org/abs/2506.12588), [recommender sampling reliability](https://arxiv.org/abs/2508.05398), [PPI++](https://arxiv.org/abs/2311.01453), [StratPPI](https://arxiv.org/abs/2406.04291), [IR evaluation with predictions](https://arxiv.org/abs/2407.02464) and [MultiPPI](https://arxiv.org/abs/2603.27414) cover much of the motivation and statistical machinery. A separate paper would need a prospective demonstration of the conditions under which changing activity defeats a cheap audit of a temporal model contrast. Otherwise use it as an evaluation tool.

## How the search was conducted

The project's [17 December OpenAlex screen](../recency_explore_study/06_STRUCTURED_LITERATURE_SEARCH.md) covered 140 deduplicated records and preserved queries and raw results. This update used targeted web and arXiv literature searches, full-text inspection of the closest papers, and references from the sampler and all-entity studies. Search families included the following.

* Temporal link prediction with historical negative training, time-encoder ablations, and repeat versus new links.
* All-entity ranking, pair membership, module reversals and temporal negative sampler alignment.
* Negative sampling with Bayes logits, loss weighting, score correction, within-group ranking and retraining.
* Repeat and explore recommendation with popularity, score adjustment and calibration.
* Full-event subsampling, budgeted evaluation, active testing, multifidelity estimation and prediction-powered ranking evaluation.

**Additional reproducible search.** On 22 December, query OpenAlex Works with the five exact search strings recorded in [novelty-search.csv](novelty-search.csv), date filter 2024-01-01 through 2026-12-22, default search ranking, up to 20 per query. The CSV preserves 99 result rows covering 84 distinct OpenAlex IDs, including irrelevant results. This was title screening plus selective abstract and full-paper review. The counts refer to database records, not papers fully read. Direct checks of the records for [Yu & Ha](https://openalex.org/W7172016218), [ATNSF](https://openalex.org/W7213408899) and [SNAM](https://openalex.org/W7220718538) returned 0, 0 and 1 indexed citations respectively. The one listed title concerns [retrospective reconstruction](https://arxiv.org/abs/2610.33171). Sparse citation records for recent work cannot establish novelty.

Public preprints count as potential overlap regardless of review status. The review prioritizes intervention, explanation and decision being tested over title similarity. This is a targeted update, not an exhaustive systematic review. Index delays, inaccessible proceedings and different vocabulary can hide relevant work.

## What would overturn our novelty assessment?

Before approving a large new grid, repeat forward and backward citation checks for Yu & Ha, ATNSF and SNAM. Check OpenAlex, DBLP, arXiv, OpenReview and current conference proceedings. Log titles, versions and exclusions. Look for any comparable study that predicts the effect of changing the negative objective and tests its failures within familiarity groups under time interventions. Different model names, weight choices or datasets alone do not establish novelty.

* If an equivalent experiment already exists, classify that component as replication. Retain a separate mechanism experiment only if it yields a different testable prediction.
* If a published adjustment reproduces the proposed corrected training in this setting, benchmark it directly and drop method novelty.
* If measured effects are indistinguishable from ordinary training variability or fail to transfer, publish the limit rather than claiming a general mechanism. Reassess dissertation scope before additional compute.

## Adversarial review log

Three independent AI subagents participated. These are simulated technical reviews. They are not human peer review or publication clearance.

|Challenge|Revision and disposition|
|---|---|
|Literature reviewer, first pass. A four-way candidate breakdown and hybrid training overlap public work.|Removed those novelty claims. Replaced the proposed contribution with a fixed-exposure test of a quantitative prediction.|
|Methods reviewer, first pass. Zero-support endpoints cannot test finite corrections. A score adjustment failing on mixed MRR cannot by itself establish reordering.|Added interior weights and a within-group test, keeping the original endpoint jobs as exploratory evidence.|
|Efficiency reviewer. Exhaustive validation can consume the entire apparent saving.|Made B conditional. Charge a validation pilot to the total budget, check activity changes, and compare at equal cost.|
|Methods reviewer, second pass. A between-group margin could hide absolute score errors. General replacement needs uncertainty beyond the interaction tests.|Added both per-group deviations and a separate simultaneous family for deciding whether an adjustment can replace retraining. Reviewer checked the reported Wikipedia table against the code and CSV.|
|Literature reviewer, second pass. The extremes can agree while the middle behaves differently.|Compare each retrained weight separately to the adjusted balanced model. Keep ordering, accuracy and score calibration distinct.|

**Remaining open issues.** No new weighted training has been run. Neither the training adjustment nor a temporal explanation is established by the Wikipedia replay. The exact match search should be refreshed at protocol lock and submission.
