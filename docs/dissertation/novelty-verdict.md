# Adversarial verdict on Option A

**Major revision. Proceed to a small diagnostic pilot. Defer a dissertation novelty claim and the 18-fit launch.** Two independent AI reviewers challenged different parts of the proposal. One looked for prior art and one tried to break the experiment. This is an internal review, not external peer review.

## What a skeptical reviewer could reject

1. **The conceptual distinction exists.** [Amnesic probing](https://aclanthology.org/2021.tacl-1.10/) distinguishes information available in a representation from information used by the model. [Last-layer retraining](https://arxiv.org/abs/2204.02937) already investigates recovering useful features despite shortcuts. These are precedents outside dynamic graphs.
2. **The individual graph experiments exist.** [What Do Temporal Graph Learning Models Learn?](https://arxiv.org/pdf/2510.09416) changes negative training examples and tests graph properties. [Yu and Ha](https://arxiv.org/pdf/2607.27861) remove a familiarity direction and use random and shuffled controls. [Vocabulary-Free Next-Event Prediction](https://arxiv.org/pdf/2611.16063#page=7) shows even untrained and input representations can do well on temporal graph probes. Combining these procedures on another architecture would be a weak claim.
3. **Limited access to pair identity is a known concern.** [Source-target identification](https://arxiv.org/abs/2411.03596) examines this for TGN affinity prediction, a different task. Do not present the example below as a new general expressivity theorem.
4. **A priority risk is unresolved.** [Pathway-Aligned Supervision](https://openreview.net/forum?id=j5v3ya2480) assigns different negative samplers to different pathways. We could access the [public abstract and reviews](https://acceptodds.com/papers/iclr2027-1760), but not the full paper. An exact precedent has not been ruled out. See the [larger literature screen](representation-review.md).

## The counterexample we ran

Run `.venv/bin/python -m scripts.recency_visibility` using the six local UCI A/C checkpoints. The [script](../../scripts/recency_visibility.py) checks weight hashes, uses zero node and edge features, and scores both candidates in the same CPU batch. [All 24 measurements](recency-visibility.csv) cover two contexts, two assignments and six fitted models. These are artificial histories evaluated with existing weights. No training comparison can be inferred from them.

|Time|History 1|History 2|
|---|---|---|
|10|Alice contacts X, Bob contacts Y|Alice contacts Y, Bob contacts X|
|20|Alice contacts Y, Bob contacts X|Alice contacts X, Bob contacts Y|
|30|Alice’s latest contact was Y|Alice’s latest contact was X|

In both histories X and Y have identical activity times. Alice and Bob do too. With no identifying features the sampled two-layer histories look identical to this implementation. **All six models tied X and Y exactly in both histories**, including identical X and Y embeddings. A probe seeing only these embeddings cannot reliably choose the newer contact when sides are randomized.

Add Alice contacting Z at time 1 in both histories. Now X and Y have distinguishable two-hop context. All six score gaps reverse sign when we exchange the contacts. Five favor the newer contact and one favors the older one. The independent reviewer also observed the transition using an extra interaction at time 5. The extra edge changes earlier activity and neighborhood structure. Models could follow that cue without computing pair recency. The example demonstrates a failure mode of the proposed test, not its prevalence on real UCI histories.

## What would make this worth pursuing?

**When pair recency is observable, does changing the weight of the same training mistakes change reliance on recency even when its recoverability is stable?**

Keep the [paired weighting design](training-intervention.md). The new requirement is a check on what the architecture can distinguish before interpreting the experiment. Do not select cases by the response of the trained models.

1. Build a randomized family of matched histories. Include the symmetric blind case, a direct pair-recency oracle, a popularity-only rule, an untrained encoder and an input-only predictor. Counterbalance which source has extra activity and which candidate is newer. Include sham edits of equal size with unchanged pair recency. Hold pair counts, candidate activity and truncation fixed. Verify the edit can reach the model through its actual sampled inputs. A positive oracle alone does not establish this.
2. Confirm the diagnostic separates rules that depend on recency from rules that ignore it. If sham edits cause comparable responses, or the intended contrast cannot reach the architecture, stop the interpretation and repair the test. Never classify a blind input as learned indifference.
3. Before training, set separate equivalence margins for probe accuracy and meaningful changes in original-scorer response using validation precision. Measure both on the same held-out pairs. Check raw inputs, untrained encoders, control labels, multiple probe capacities and a common retrained head. A weak probe cannot establish information loss. A nonsignificant difference cannot establish equal recoverability.
4. Retain the original ranking contrasts as primary. If the familiar-ranking result replicates, test whether the model response to the controlled edit changes beyond shams, while probe differences lie inside the prespecified equivalence band. Test the same locked claim on an independent stream. If both change, report both. If neither is precise, keep the mechanism unresolved. Even a successful result is conditional on the probe family and interventions.

**Decision boundary.** The potential contribution is a replicated explanation of when training emphasis changes reliance on an accessible signal, with a demonstrated boundary where the architecture hides it. Neither the method list, the toy graph nor a failed literature search can establish that contribution. No new architecture, training remedy or claim about all dynamic GNNs is warranted yet.
