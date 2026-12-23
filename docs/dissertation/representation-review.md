# What does a dynamic GNN learn from the mistakes we penalize?

**Pre-training requirement** · [Adversarial verdict and six-checkpoint counterexample](novelty-verdict.md). Validate that the model can observe the timing change before interpreting its response.

**Recommendation: keep the matched training experiment. Add one diagnostic that separates the information available to the model from the information its scoring function uses.** The broad topic of Option A has substantial precedents. A narrow, testable comparison remains plausible. This is a targeted literature review and a proposed extension to the [existing decision](research-decision.md).

## The question in one example

An editor has visited Earth recently and Mars a long time ago. Both pages are familiar. A bonus for familiarity cannot put Earth ahead of Mars. Training might still change their order. If it does, can a new scoring function recover the old distinction from the trained model's frozen outputs?

Three observations answer different questions.

1. **Behavior.** Did training change how accurately the original model orders familiar pages? The [existing experiment](training-intervention.md) measures this separately for familiar and unfamiliar answers.
2. **Available information.** Can a simple, separately trained predictor read which page was visited more recently from the frozen representations? This is a probe. A failed probe only limits what that predictor could recover.
3. **Use.** Does the original scorer change its preference when we change the relative timing of those visits while controlling other cues? This tests sensitivity to a specific change. It cannot prove what a person would do.

Familiarity separates groups. Recency differentiates items inside the familiar group. **A familiarity probe alone cannot explain why two already familiar items trade places.** Recency among familiar candidates is the first mechanism to test. Keep discovery rankings as a separate behavioral outcome. A never-visited pair has no prior pair recency.

## What already exists

These are the most consequential overlaps from the screen. The final column describes what still needs to be demonstrated in our experiment.

|Prior study and evidence checked|Existing contribution|Implication for our study|
|---|---|---|
|[What Do Temporal Graph Learning Models Learn?](https://arxiv.org/pdf/2510.09416), directionality and temporal-pattern experiments|Tests eight models on eight characteristics, varies training negatives including reverse edges, and probes recency behavior with constructed streams.|The broad claim that training changes which graph properties a model learns is occupied. Isolate loss weight while holding the actual comparisons constant.|
|[Back to All-Entity Ranking](https://arxiv.org/pdf/2607.27861), §III.B, Tables I and XI|Projects a seen-versus-unseen pair direction out of CRAFT-R before scoring and compares random and shuffled-label directions. Also studies changes in evaluation and loss.|Closest mechanism precedent. Repeating this projection on TGAT would be thin. Ask whether different weighting changes reliance on **relative recency within familiar pairs**, holding exposure fixed.|
|[Robust Training of Temporal GNNs using Nearest Neighbours based Hard Negatives](https://arxiv.org/pdf/2402.09239), Fig. 1|Visualizes embeddings of previous, target and random destinations on Wikipedia to motivate harder negatives.|A visualization of separation cannot establish that the original scorer uses a distinction.|
|[ATNSF](https://ijcai.org/proceedings/2026/0302.pdf), Algorithm 1 and Fig. 4, and [CurNM](https://arxiv.org/pdf/2407.17070), sampling procedure|Mix historical and random negatives or change the difficulty of negatives during training.|No novelty in the fraction sweep. Match the identities of both rivals and change their loss weights.|
|[Pathway-Aligned Supervision](https://openreview.net/forum?id=j5v3ya2480), [mirrored abstract and public reviews](https://acceptodds.com/papers/iclr2027-1760)|Assigns different samplers to node and pair scoring paths and compares a shared mixture. The review record reports the five-step mixture grid.|High overlap risk for claims about which path receives which supervision. Full paper access remains unverified. Resolve before claiming priority.|
|[SNAM](https://arxiv.org/pdf/2610.04869), Table 3 and Appendix|Contrasts hybrid training with source activity adjustment. The adjustment cancels when comparing destinations for one source and time.|Correction versus retraining has precedent. Our test concerns residual order among candidates where a group offset cancels.|
|[DyG2Vec](https://arxiv.org/pdf/2210.16906), §4.3 and frozen-encoder experiments|Fits a decoder to frozen temporal representations and compares random and pretrained encoders.|Frozen readouts and random-encoder controls are established. Use them to compare the same recency signal across matched objectives.|
|[teneNCE](https://arxiv.org/pdf/2408.12753), Table 4, and [Temporal-Aware Evaluation and Learning](https://arxiv.org/abs/2412.07273), abstract|Ablates reconstruction and contrastive objectives or trains to reduce clustered prediction errors.|A change in prediction quality after a loss change does not locate where that change occurred.|
|[Representation Integrity](https://arxiv.org/abs/2511.20873), abstract, and [T-GRAB](https://arxiv.org/pdf/2507.10183), diagnostic tasks|Measure how embedding changes track evolving networks or assess temporal capabilities on synthetic tasks.|Use ground-truth synthetic controls to validate the diagnostic. A generic benchmark would duplicate prior work.|
|[I-DIDA](https://arxiv.org/pdf/2311.14255), intervention design, and [CoDy](https://arxiv.org/pdf/2403.16846), method|Intervene on disentangled dynamic representations during training or explain individual predictions through counterfactual subgraphs.|Interventions are established. Measure the difference in response to the same edit after two controlled training treatments.|
|[Causal Temporal Graphs](https://proceedings.mlr.press/v327/rahman26a.html), proceedings abstract|Generates temporal graphs with known causal structure and tests perturbations including shuffled times.|Use a known generating process before interpreting edits to real histories.|
|[Hewitt and Liang](https://aclanthology.org/D19-1275/), probe methodology, and [Byrd and Lipton](https://arxiv.org/abs/1812.03372), optimization study|Probe capacity can drive apparent recoverability. Weighting effects can depend on training duration.|Include control labels, matched capacity and fixed update counts. These are methodological precedents outside temporal GNNs.|

The closest collision is the combination of the first two papers. A reviewer could reasonably ask why varying supervision and then applying a familiar representation test deserves a separate contribution. The answer must be a **specific result that distinguishes explanations**. Merely putting those techniques together is weak.

## One path with a clear stopping point

Keep the existing 18-fit UCI plan: the same positive and two rivals, 20/80, 50/50 and 80/20 loss emphasis, explicit elapsed time on/off and three paired seeds. Keep the previously defined six primary ranking contrasts, validation precision check and independent replication rule. Save checkpoints at epochs 5, 25 and 50. Do not launch another training grid for this extension.

**Before fitting**, freeze the following as a secondary study. The implementation and its effect margins still need validation. Use the same histories, available candidate pairs and chronological splits across conditions.

- **Probe the encoder.** On two familiar candidates with unequal strictly prior last-visit times, predict which was more recent. Randomize left/right order. Use outgoing source history as the label. Freeze each encoder and train a fresh, capacity-matched readout per encoder. Give it only source and destination embeddings and their interactions. Compare against activity-only, shuffled-label and untrained-encoder controls. Keep source identity and pair memorization in check with a held-out-source sensitivity analysis. Do not give the probe timestamps or history counts as inputs.
- **Test the original scoring function.** In a synthetic stream, exchange which candidate is associated with the more recent encounter. Use compensating edits on a second matched source to preserve destination activity at each timestamp, pair counts, source schedules and familiarity. Exclude collisions, simultaneous positives and edits that change neighborhood truncation in the primary diagnostic. Replay from before the edits. Check that restoring the original history restores scores. Include an unrelated edit and a model that ignores timestamps as controls. Explicit time removal still leaves chronological neighborhood order available.
- **Measure a paired response.** For each probe pair, record whether the original model prefers the left candidate when it was more recent, then when it was older. Count ties as half. Subtract the two indicators and average. Compare this sensitivity between .8 and .2 on the same pairs. Report the probe accuracy difference separately. Use paired source uncertainty and seed-specific signs. Validate power and set separate practical margins for both measures before viewing their test results. A nonsignificant difference cannot establish stable recoverability.
- **Refit the scorer as a follow-up.** Train identical fresh scoring heads on each frozen encoder under the same balanced objective. Compare with the original heads. If ranking differences shrink, readout learning is a plausible contributor. Separately trained embedding spaces may use different coordinates, so swapping heads directly is unreliable.

|Observation after reweighting|Defensible interpretation|
|---|---|
|Recoverability is demonstrably similar, original sensitivity changes|The trained predictor responds differently to timing even though the chosen readout can still recover it. This does not identify a single layer as the cause.|
|Both change reproducibly|Representation accessibility and behavior move together. Test the balanced readout and controls before claiming mediation.|
|Only recoverability changes|The detected feature difference has no demonstrated consequence for that decision.|
|Ranking changes, timing response does not|The recency explanation lacks support. Preserve the ranking result. Avoid searching dozens of features after seeing the answer.|
|Effects are imprecise or fail replication|Report the limitation. Do not claim information loss, equivalence or a new training remedy.|

**Decision.** Continue with the existing behavioral study. Pilot the diagnostic first on a synthetic positive control that requires recency and a negative control where only popularity matters. If the diagnostic cannot tell them apart, stop interpreting it. If the predeclared familiar-ranking effect fails, report the prespecified diagnostic as exploratory and do not expand the mechanism study. Any claim about another architecture requires separate replication. No remedy is justified until a harmful behavior is reproducible.

## Search record and uncertainty

The [OpenAlex log](representation-search.csv) records seven exact queries with the first 25 results each in default order. The 175 records resolve to 159 unique OpenAlex IDs. Titles were screened for temporal or dynamic graph supervision, embeddings, interpretable behavior and interventions. Exclude unrelated uses of dynamic graphs, static-only prediction and unrelated modalities from direct precedent. The results include false positives. The table reflects selective methods, figure and abstract checks, supplemented by targeted web searches and the [earlier citation screen](citation-check.csv). These counts overlap and should not be added. This was not a full-text review of 159 papers.

An independent adversarial search flagged the hard-negative embedding plot and I-DIDA interventions. That search and this review did not verify a study combining fixed rival exposure, familiarity-loss reweighting and paired tests of both decodability and use of the same within-group timing cue. This is a provisional gap. Index lag, vocabulary differences and the unavailable PAS full text prevent a priority guarantee. An equivalent study would make this component a replication. Check PAS and updated citations before submitting a novelty claim.
