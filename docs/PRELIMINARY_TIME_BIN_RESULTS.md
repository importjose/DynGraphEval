# Preliminary Elapsed-Time Bin Results

This report is organized as cumulative learning slices. Each slice answers one question and introduces only the concepts needed for the next slice.

> Status: seed 0 is preliminary. Nine of twelve cells are complete. TGN day, week, and month remain incomplete. Seeds 1 and 2 are required for final claims.

---

## Slice 1 — What are we binning?

For every historical interaction, the model calculates its age relative to the current event:

`age = current time − historical interaction time`

The experiment replaces the continuous age with an integer:

`bin index = floor(age / bin width)`

Example for an age of 5.5 hours:

| Width setting | Calculation | Bin index |
|---|---:|---:|
| Hour | floor(5.5 / 1) | 5 |
| Day | floor(5.5 / 24) | 0 |
| Week | floor(5.5 / 168) | 0 |
| Month | floor(5.5 / 720) | 0 |

The four width settings do **not** mean there are only four bins. Every setting creates its own sequence of integer bins.

---

## Slice 2 — How many bins does each width create?

For test historical-neighbor ages, the maximum observed age is 2,668,028 seconds, or 30.88 days.

| Width | Training: range (occupied) | Validation: range (occupied) | Test: range (occupied) |
|---|---:|---:|---:|
| Hour | 0–515 (510) | 0–615 (605) | 0–741 (**725**) |
| Day | 0–21 (22) | 0–25 (26) | 0–30 (**31**) |
| Week | 0–3 (4) | 0–3 (4) | 0–4 (**5**) |
| Month | 0 only (1) | 0 only (1) | 0–1 (**2**) |

The range gives the smallest and largest observed index. The occupied count is the number of distinct indices within that range that actually occur. For example, test hour indices span 0–741, which allows 742 possible integers, but only 725 appear; 17 indices have no observations. These counts are calculated separately for each split, not added together. The indices feed the cosine encoder; they are not independent learned lookup-table embeddings.

Month technically has two test bins, but only 27 of 870,675 valid test ages enter bin 1. Training sees only month bin 0.

---

## Slice 3 — Where do historical ages fall?

| Percentile | Elapsed age |
|---|---:|
| 10% | 13.5 minutes |
| 25% | 1.53 hours |
| 50% | 16.1 hours |
| 75% | 2.22 days |
| 90% | 6.09 days |
| 99% | 20.1 days |

Fraction placed in bin 0:

| Width | Historical neighbors | TGN endpoint-message proxy |
|---|---:|---:|
| Hour | 21.2% | 70.8% |
| Day | 59.7% | 90.6% |
| Week | 91.6% | 96.7% |
| Month | 99.997% | 99.7% |

Hour bins preserve substantial variation. Week and month bins erase almost all short-term distinctions.

---

## Slice 4 — What happened in TGAT?

| Bin | Standard MRR | Frozen Recency | Online Recency |
|---|---:|---:|---:|
| Hour | **0.6251** | **0.8180** | **0.8056** |
| Day | 0.5119 | 0.7784 | 0.7623 |
| Week | 0.3904 | 0.7093 | 0.6988 |
| Month | 0.3683 | 0.6828 | 0.6735 |

Hour is strongest on all three metrics. Standard MRR falls by 0.2568 from hour to month.

---

## Slice 5 — What happened in GraphMixer and TGN?

### GraphMixer

| Bin | Standard MRR | Frozen Recency | Online Recency |
|---|---:|---:|---:|
| Hour | **0.5322** | **0.8103** | **0.7970** |
| Day | 0.4363 | 0.7716 | 0.7570 |
| Week | 0.3651 | 0.7133 | 0.7034 |
| Month | 0.3676 | 0.7006 | 0.6925 |

### TGN currently complete

| Bin | Standard MRR | Frozen Recency | Online Recency |
|---|---:|---:|---:|
| Hour | **0.6690** | **0.8129** | **0.8013** |

TGN day, week, and month remain incomplete.

---

## Slice 6 — How does hour binning compare with no binning?

| Architecture / encoding | Standard | Frozen | Online |
|---|---:|---:|---:|
| TGAT learned continuous | 0.5760 | 0.7764 | 0.7694 |
| TGAT fixed continuous | **0.6335** | **0.8218** | **0.8112** |
| TGAT hour bin | 0.6251 | 0.8180 | 0.8056 |
| GraphMixer continuous | **0.5762** | **0.8186** | **0.8066** |
| GraphMixer hour bin | 0.5322 | 0.8103 | 0.7970 |

TGAT hour binning beats learned continuous encoding and nearly matches fixed continuous encoding. GraphMixer continuous encoding remains better than its hour-bin condition.

---

## Slice 7 — What can we conclude so far?

1. Hour is the strongest completed discrete width.
2. Coarser bins progressively erase useful elapsed-time distinctions.
3. Month binning is functionally close to a constant-time condition.
4. The effect depends on architecture.
5. Standard MRR is more sensitive to bin width than Recency MRR.
6. These are seed-0 patterns, not final statistical claims.

Remaining work:

- Complete TGN day, week, and month for seed 0.
- Complete seeds 1 and 2 for all twelve bin conditions.
- Calculate paired seed differences and uncertainty intervals.
- Keep primary comparisons within architecture.
