# Current repository protocol audit

Audit date: 2026-12-17 UTC.

Repository commit at audit: `0b375c34861b15f77f07566cc6f6e85573c4b4cf`, with a dirty working tree. Results must use their recorded source-tree hashes rather than this commit alone.

## 1. Actual baseline run configuration

The validated TGAT seed-0 run log records:

- dataset: `tgbl-wiki`;
- model: TGAT;
- batch size target: 200;
- historical neighbors: 20;
- neighbor strategy: recent;
- learning rate: 0.0001;
- optimizer: Adam;
- maximum epochs: 50;
- patience: 5;
- training negatives per positive: 1;
- training negative strategy: `random`;
- training loss: `pointwise`;
- seed: 0.

Evidence:
- `runs/tgbl-wiki/tgat/seed0/4956263/run.log`
- `runs/tgbl-wiki/tgat/seed0/4956263/training_manifest.json`

The zero-time result used for initial motivation:
- `runs/tgbl-wiki/tgat_no_enc/seed0/4956266/`

Before any formal reuse, verify full manifests, hashes, candidate-cache identity, and validity classification for both runs.

## 2. Current training loop

For each canonical chronological batch, the trainer:

1. reads positive source, destination, timestamp, and edge IDs;
2. requests `batch_size * train_neg_num` sampled negatives;
3. repeats each positive timestamp for its negative;
4. computes temporal embeddings for positive and negative edges;
5. scores both with the link predictor;
6. applies the selected loss;
7. updates model parameters.

Evidence: `models/tgat/patches/train_link_prediction.py`, especially the training loop around negative sampling, embedding computation, and `train_loss_fn.forward(...)`.

## 3. Current pointwise loss

`src/TGB_TPNet/utils/metrics.py::LossFunction` concatenates positive and negative logits, attaches one and zero labels, and applies `binary_cross_entropy_with_logits`.

With one negative per positive, each retained event contributes one positive and one negative logit. This is balanced sampled classification, not direct optimization of MRR.

## 4. Current random sampler

`src/TGB_TPNet/utils/utils.py::NegativeEdgeSampler.random_sample`:

- repeats each batch source for the requested negatives;
- samples destination IDs uniformly from `self.unique_dst_node_ids`;
- does not use the supplied positive destinations in the sampling logic;
- does not explicitly exclude the current positive or another same-source/same-time positive;
- draws from the sampler's precomputed destination universe, rather than a per-event strict-prior universe.

Consequences to measure:

1. **Positive collisions:** a sampled destination may equal a true current destination.
2. **Same-time conflicts:** with multiple positives for a source at a timestamp, one can be sampled as a negative for another.
3. **Availability policy:** if the sampler is initialized from the full training arrays, destinations that first appear later in training can be sampled earlier. This must be verified from construction arguments and documented; it is not necessarily label leakage, but it differs from the proposed strict-prior universe.
4. **Historical overlap:** the unrestricted random destination may already be in the source's history.

Existing results should not be silently relabeled as collision-safe or nonhistorical.

## 5. Proposed negative pools

For source `u` at timestamp `t`:

- `V(<t)`: destination IDs globally observed strictly before `t` in the training stream;
- `D_u(<t)`: unique destinations previously visited by `u`;
- `P_u(t)`: all true destinations of `u` at the current timestamp.

Pools:

- Historical: `(V(<t) intersect D_u(<t)) minus P_u(t)`.
- Nonhistorical: `V(<t) minus (D_u(<t) union P_u(t))`.

Properties:

- same source and prediction timestamp;
- both use the same causally available destination universe;
- no current true destination can be a negative;
- no future information is needed;
- pools are disjoint;
- nonhistorical means new to the source, not globally new.

## 6. Proposed shared loss mask

A positive contributes to training loss only if both pools are nonempty. The mask is deterministic and identical across all four conditions and seeds.

Critical distinction:

- **Loss filtering:** excluded positives do not contribute direct supervised loss.
- **Stream filtering:** removing them from graph history would change the data-generating context.

Only loss filtering is permitted. Excluded events remain in the full chronological stream and update subsequent history after their timestamp group.

The mask must not be reused as a validation/test filter. Evaluation remains on the original full splits under each metric's native eligibility rules.

## 7. Current Recency evaluation

`evaluate/negative_sampler.py` builds source-specific candidates from strict-prior destination history.

Frozen policy:
- starts from training and validation history;
- never adds test interactions to candidate history.

Online policy:
- starts from training and validation history;
- adds a test timestamp group only after all events in that group are scored.

Candidate construction:
- excludes all true same-source destinations at the query timestamp;
- walks historical destinations newest to oldest;
- keeps unique destinations;
- stops at 999;
- does not random-fill sparse candidate lists;
- excludes queries with no candidate.

This is causally safer than the current training random sampler but answers a different question.

## 8. Important metric interpretation

The current cap of 999 is larger than the observed maximum online candidate count (453 in inspected metrics), so full-cap MRR ranks against all available source-history alternatives for those runs. Recency ordering matters for capped-K curves but not for the full set once all candidates fit below the cap.

The median candidate count is four. Hits@10 is therefore not a meaningful retrieval statistic without conditioning on candidate-set size. The evaluator also inserts/scores the known positive, so this is ranking, not open-world candidate retrieval.

## 9. Return and Explore definitions

Current `pretest_stratum` is based on whether a pair appeared in training/validation. It is stable throughout test.

The proposed primary label is strict online novelty:
- Return if the pair occurred strictly before the query;
- First-time Explore otherwise;
- same-time events are classified before group update.

A pair marked pre-test Explore can become online Return after an earlier test interaction. Both labels must be preserved and cross-tabulated.

## 10. Model-path interpretation

TGAT explicitly computes time differences between the query and sampled historical neighbors, passes them through `TimeEncoder`, and combines these features with node and edge history in temporal attention.

The zero-output condition removes this explicit feature contribution but retains:
- chronological event ordering;
- recent-neighbor selection;
- timestamp-based history cutoffs;
- node/edge features and structural history.

Therefore the contrast estimates the utility of explicit time-encoder outputs under the implementation, not the utility of every temporal signal.

## 11. Audit findings requiring Phase 2 measurement

- Frequency of positive/same-time collisions in the legacy random sampler.
- Fraction of legacy random negatives that are historical for their source.
- Whether legacy random sampling exposes destination IDs before first observed availability.
- Retention under the proposed both-pools-exist mask.
- Retention by strict Explore/Return and inactivity category.
- Number of empty-loss canonical batches.
- Whether enough distinct sources and Explore events remain for the proposed comparison.

No new training should start before these quantities are known.
