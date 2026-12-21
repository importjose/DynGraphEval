# Phase 1 synthesis

Status: complete for study-design purposes on 2026-12-17. Publication-level novelty review should still be repeated with institutional database access before submission.

## 1. What we learned

### The baseline training is conventional

Original TGAT and TGN public implementations train with one random negative per positive and binary cross-entropy. Our current runs follow that basic pattern, although our adapted TGB pipeline, timestamp batching, and evaluation differ from the original papers.

### The current local random sampler is not the proposed control

It samples from a precomputed destination universe without explicitly excluding current positives or separating historical from nonhistorical destinations. The proposed experiment therefore needs four fresh runs per seed, not reuse of legacy A/B cells.

### Historical-negative training is established prior work

- ENS uses a curriculum over random and historical edges with temporal proximity.
- CurNM uses source-specific historical neighbors, random negatives, hard-negative caches, and temporal-aware selection.
- RP-NS uses recent global popularity to create hard training negatives.

The sampler concept is not novel.

### The defensible study is mechanistic

The potentially useful question is whether negative familiarity changes the measured utility of explicit TGAT time features, especially for strict first-time connections and different source-inactivity regimes.

The clean experimental features are:
- one negative in every condition;
- disjoint historical and nonhistorical pools;
- same source and timestamp;
- shared both-pools-exist positive mask;
- learned versus zero time output;
- strict Return/Explore outcomes;
- inactivity-stratified analysis;
- full-population evaluation and guardrails.

## 2. Final Phase 1 research question

> **On a shared loss-eligible event population, does training TGAT against a source's historical rather than nonhistorical destinations change the contribution of explicit elapsed-time features to ranking strict first-time links, and does that interaction vary with source inactivity?**

Plain language:

> When choosing between something familiar and something new, does training with familiar wrong answers change how much the model benefits from knowing the timing—and is that different after an hour versus a week of inactivity?

## 3. Final proposed grid

| Condition | Explicit time output | One training negative from |
|---|---|---|
| A | Learned TGAT encoder | Nonhistorical pool |
| B | Zero output | Nonhistorical pool |
| C | Learned TGAT encoder | Historical pool |
| D | Zero output | Historical pool |

Seeds 0, 1, and 2: 12 fresh runs, only after Phase 2 support analysis and explicit launch approval.

## 4. What Phase 2 must answer before training

A data-only chronological audit must measure:

1. How many training events have both pools?
2. How many distinct sources remain?
3. How many strict Explore and Return events are represented after loss masking?
4. How is retention distributed across inactivity categories?
5. How often does the legacy sampler collide with positives or select historical/future-availability destinations?
6. How many full-stream batches contain no retained loss events?

If support is inadequate, stop for a design decision. Do not silently add random fallback, merge test-defined categories, or remove events from history.

## 5. Claim boundaries after Phase 1

Supported positioning:

> Historical hard negatives are known to improve temporal-model training. We study a controlled mechanism not isolated in the closest reviewed work: how source-specific negative familiarity interacts with explicit elapsed-time output for first-time links across source inactivity.

Unsupported positioning:

- first historical-negative training method;
- first source-specific historical sampler;
- proof that the model understands time;
- open-world discovery of new destinations;
- universal conclusions from tgbl-wiki;
- confirmation from additional seeds on the already inspected test set.

## 6. Phase 1 completion review

Reviewed for internal consistency:

- no binning or fixed-encoder condition remains in the primary study;
- no 50/50 mixture remains in the initial grid;
- historical and nonhistorical pools are disjoint;
- filtering applies to loss only, not stream history;
- evaluation uses full original populations;
- legacy baselines are exploratory only;
- direct prior work is acknowledged;
- novelty language is bounded;
- no jobs have been authorized or launched.

## 7. Recommendation

Proceed to Phase 2 data-only implementation. Do not implement the training intervention until the retention and collision audit is reviewed and the user approves the frozen protocol.
