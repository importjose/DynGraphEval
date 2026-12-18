# Literature and prior-art findings

Status: initial focused review, not a complete systematic review. Claims below are limited to the cited papers and inspected public code.

## 1. TGAT

**Paper:** Xu et al., *Inductive Representation Learning on Temporal Graphs*, arXiv:2002.07962.

Relevant findings:
- TGAT introduces functional time encoding and temporal self-attention.
- Its link-prediction objective uses observed edges and negatives drawn from a node-space negative distribution. The paper denotes a general number `Q` of negative samples; that equation alone does not establish that every experiment uses exactly one.
- The inspected public training script samples one negative destination per positive batch row and applies binary cross-entropy separately to positive and negative scores.
- The original experiments emphasize transductive and inductive/new-node link prediction, not our proposed source-inactivity x strict first-time-pair x time-ablation interaction.

Original-code evidence, inspected at commit `66b2ccdd6d466f342900d8837c21224a49eda7e5`:
- `learn_edge.py`: `train_rand_sampler.sample(size)` for a batch of `size` positives.
- `learn_edge.py`: one all-ones and one all-zeros label vector, each of length `size`.
- `learn_edge.py`: `BCELoss` on positive and negative probabilities.

Bounded conclusion: TGAT establishes learned continuous time features and random sampled-negative training. It does not establish novelty or prior completion of our exact matched historical-vs-nonhistorical training design.

## 2. TGN

**Paper:** Rossi et al., *Temporal Graph Networks for Deep Learning on Dynamic Graphs*, arXiv:2006.10637.

Relevant findings:
- TGN is a memory-based framework that updates node state from temporal events and can include elapsed-time encodings in messages/embeddings.
- The inspected public self-supervised training script constructs a random edge sampler, samples one negative batch with the same size as the positive batch, and applies binary cross-entropy to positive and negative probabilities.
- TGN's memory means a zero explicit-time feature does not remove event order or all temporal information.

Original-code evidence, inspected at commit `d55bbe678acabb9fc3879c408fd1f2e15919667c`:
- `train_self_supervised.py`: `train_rand_sampler = RandEdgeSampler(...)`.
- `train_self_supervised.py`: `train_rand_sampler.sample(size)`.
- `train_self_supervised.py`: `BCELoss` on one positive and one negative score per positive row.

Bounded conclusion: TGN is suitable as a later memory-based replication, but it complicates the meaning of a time-feature ablation and the handling of loss-masked events.

## 3. GraphMixer

**Paper:** Cong et al., *Do We Really Need Complicated Model Architectures For Temporal Networks?*, arXiv:2302.11636.

Relevant findings:
- GraphMixer uses link encoding over sampled temporal neighbors plus a node encoder over longer history.
- Its original public CLI defaults to `--neg_samples 1` and supports additional negative samples.
- Its public code computes separate positive and negative classification losses.
- In this repository, native GraphMixer initializes its time encoder with non-trainable frequencies. This conflicts with the current study's decision to exclude a special fixed-encoder comparison and makes GraphMixer an optional, separately justified extension.

Original-code evidence, inspected at commit `c84f1e0bee4eed848872a966b8166d741e240713`:
- `train.py`: default `--neg_samples 1`, `--extra_neg_samples 5`.
- `link_pred_train_utils.py`: training uses the configured negative count.
- `model.py`: sums positive and negative classification losses.

Bounded conclusion: GraphMixer is not part of the primary grid.

## 4. Better evaluation for dynamic link prediction

**Paper:** Poursafaei et al., *Towards Better Evaluation for Dynamic Link Prediction*, arXiv:2207.10128, NeurIPS 2022.

Relevant findings:
- Random negative evaluation can be easy on sparse graphs and can inflate apparent performance.
- The paper proposes historical and inductive negative-sampling strategies for **evaluation**.
- Historical negatives are previously observed edges absent at the current time; this tests whether a method can distinguish when an edge should reoccur rather than always predicting any previously seen edge.
- The paper reports that model performance and ranking change under harder negative strategies.

Bounded conclusion: historical negatives and their evaluation motivation are prior art. Our work must not claim otherwise. This paper does not, based on the initial review, establish our exact training intervention and time-feature interaction analysis.

## 5. Temporal Graph Benchmark

**Paper:** Huang et al., *Temporal Graph Benchmark for Machine Learning on Temporal Graphs*, arXiv:2307.01026.

Relevant findings:
- TGB frames dynamic link prediction as ranking each positive against multiple negatives and reports MRR.
- TGB evaluation mixes historical and random negatives, fixing source and timestamp while sampling destination nodes.
- The paper states that it samples equally from historical and random negatives when enough historical negatives exist, otherwise increasing the random fraction.
- This concerns standardized evaluation and is not equivalent to our proposed training design.

Bounded conclusion: our current Standard MRR inherits a benchmark candidate distribution distinct from our custom source-specific Online Recency candidates.

## 6. Enhanced Negative Sampling (ENS)

**Paper:** Gao et al., *Towards a Better Negative Sampling Strategy for Dynamic Graphs*, Neural Networks 2024, DOI: 10.1016/j.neunet.2024.106175.

This is direct prior work on **training-time** negative sampling for temporal graphs.

Relevant findings:
- ENS argues that ordinary random training negatives can be too easy.
- It defines previously seen edges as hard/historical negatives and uses historical dependence plus temporal proximity.
- A curriculum scheduler progressively changes the proportion and temporal difficulty of historical negatives.
- It reports improvements when integrated with multiple temporal models, including public implementations for TGAT and TGN.

Code inspected at `qqaazxddrr/ENS`, commit `c28bc9e3fa9de8288bb5d00412200647d529f7f5`:
- the curriculum sampler constructs a global set of prior edges absent from the current batch interval;
- sampled historical negatives can carry their own source, rather than holding each positive source fixed;
- its schedule mixes random and historical edges and weights historical edges using temporal proximity.

Difference from our proposed factorial design:
- our historical and nonhistorical negatives hold the positive source and timestamp fixed;
- our pools are per-source and disjoint;
- our first experiment compares the two extremes at matched count rather than optimizing a curriculum;
- our outcome of interest is the interaction with explicit time-feature removal, strict first-time links, and source inactivity.

Bounded conclusion: training temporal models with historical hard negatives is clearly prior art. ENS substantially narrows any novelty claim.

## 7. Curriculum Negative Mining (CurNM)

**Paper:** Chen et al., *Curriculum Negative Mining For Temporal Networks*, arXiv:2407.17070; Neural Networks 2025, DOI: 10.1016/j.neunet.2025.107858.

This is the closest identified work.

Relevant findings:
- CurNM builds per-positive, source-specific negative pools containing random negatives and source historical neighbors.
- It defines historical neighbors as destinations previously connected to the source but not connected at the current time.
- It adds model-aware hard negatives, temporal-aware selection, and annealed random negatives.
- It evaluates across 12 datasets and three TGNNs and compares random, recent, ENS, and CurNM training.
- The paper explicitly treats historical neighbors as difficult alternatives and uses temporal proximity in negative selection.

Difference from our proposed analysis:
- CurNM optimizes a curriculum method; our grid is a deliberately simple matched-count contrast between disjoint historical and nonhistorical pools.
- Our key mechanism contrast is learned time output versus zero time output.
- Our primary outcome separates strict online first-time pairs from Returns and stratifies by source inactivity.
- Our shared both-pools-exist mask isolates negative family but restricts the training population.

Bounded conclusion: source-specific historical-negative training is also prior art. The defensible focus of our study is no longer the negative sampler itself; it is the controlled time-feature and inactivity analysis.

## 8. Recently Popular Negative Sampling

**Paper:** Bogacki et al., *Temporal Graph Models Fail to Capture Global Temporal Dynamics*, arXiv:2309.15730.

Relevant findings:
- The paper identifies score saturation and weaknesses caused by uniformly random training negatives.
- It proposes Recently Popular Negative Sampling (RP-NS): 90% of negatives from a time-evolving recent-popularity distribution and 10% uniformly random.
- It reports improved hard-candidate rankings for TGN and DyRep on `tgbl-coin` and `tgbl-comment`.
- It also emphasizes that negative sampling strongly shapes what temporal models learn and how they evaluate.

Difference from our proposal:
- RP-NS targets global destination popularity shifts rather than source-specific historical familiarity.
- It does not provide our learned-time versus zero-time factorial contrast or source-inactivity/strict-Explore analysis.

Bounded conclusion: improving temporal-model training through temporally hard negatives is established prior work beyond ENS/CurNM.

## 9. Repeat-aware recommendation literature

Two adjacent works are relevant to interpretation rather than direct protocol duplication:

- Wang et al., *Modeling Item-Specific Temporal Dynamics of Repeat Consumption for Recommender Systems* (WWW 2019), DOI: 10.1145/3308558.3313594, models short-term and lifetime repeat-consumption patterns and discusses balancing consumed versus novel items.
- Du et al., *Enhancing Repeat-Aware Recommendation from a Temporal-Sequential Perspective* (CIKM 2023), DOI: 10.1145/3583780.3614866, models temporal and sequential patterns for repeat recommendation.

These works establish that repeat/explore behavior and time gaps are meaningful in recommendation. They do not, from the screened methods, duplicate our temporal-GNN time-output ablation under disjoint source-specific negative families.

## 10. What appears different in the proposed study

The proposed contribution is the controlled intersection of:

1. learned explicit elapsed-time features versus zero output;
2. one historical versus one nonhistorical destination negative;
3. a shared event mask where both pools exist;
4. strict first-time pair versus Return outcomes;
5. source-inactivity strata;
6. Online Recency ranking plus Standard-performance guardrails.

This combination may be useful, but novelty is **not yet established**. A broader search must cover:
- training-time hard/historical negative sampling for temporal graphs;
- repeat-versus-explore recommendation and next-item prediction;
- time-aware negative sampling;
- first-time edge prediction and temporal cold-start studies;
- interaction analyses involving time-feature ablations.

## 11. Revised literature gap statement

Safe current wording:

> Existing work already uses random, historical, recent-popularity, and model-aware hard negatives to train temporal graph models. We use a simple matched design to study a different mechanism: whether source-historical versus source-nonhistorical training changes the measured utility of explicit elapsed-time features for strict first-time links across source-inactivity regimes.

Unsafe current wording:

> We are the first to train temporal GNNs with historical negatives.

## References and source versions

See [`sources/README.md`](sources/README.md). Paper metadata snapshots are stored as `sources/arxiv_*.xml` for traceability. Public code was inspected at the commit hashes recorded above; local excerpts are summarized rather than vendored.
