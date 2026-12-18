# Structured literature search

Search date: 2026-12-17 UTC.

## Method

Database/API: OpenAlex Works API, ranked text search.

Queries:

1. `temporal graph historical negative sampling training`
2. `dynamic link prediction hard negative sampling`
3. `continuous time dynamic graph negative sampling`
4. `temporal graph time aware negative sampling`
5. `repeat explore recommendation temporal negative sampling`
6. `first time link prediction temporal graph`

The first 25 records per query were retrieved: 150 query records, 140 unique OpenAlex works after deduplication.

Raw search response:
- `sources/openalex_search_2026-12-17.json.gz`

Supplemental searches:
- arXiv title/author search for close works;
- full-text search through ar5iv for accessible papers;
- Crossref/Semantic Scholar metadata for DOI-only close works;
- public repository inspection where author code was available.

## Screening rules

Include as close prior work when a study addresses at least one of:
- training-time negative sampling for temporal/dynamic link prediction;
- historical, recent, hard, or time-aware negatives;
- repeat-versus-novel temporal prediction;
- explicit temporal-feature ablation related to negative construction.

Exclude from close comparison when primarily about:
- temporal knowledge-graph completion with materially different entity/relation setup;
- static link prediction without temporal negative construction;
- anomaly detection, graph clustering, or time-series forecasting;
- robustness/attacks without relevant training-negative analysis;
- non-graph repeatability in other scientific domains.

Architecture and benchmark papers were retained as protocol context even if not negative-sampling contributions.

## Screening outcome

### Tier 1: direct training-negative prior work

| Work | Training negatives | Temporal mechanism | Models/data | Relation to this study |
|---|---|---|---|---|
| Gao et al. 2024, ENS | Curriculum mix of random and global historical edges; temporal-proximity difficulty | Historical dependence and temporal proximity | Includes TGAT/TGN code | Establishes historical hard-negative training; does not hold each positive source fixed or analyze zero-time x strict Explore x inactivity |
| Chen et al. 2025, CurNM | Per-source random + historical-neighbor + model-hard pool; adaptive curriculum | Temporal-aware selection and recent activity | 12 datasets, 3 TGNNs | Closest work; source-specific historical training already done; no identified learned-vs-zero-time factorial inactivity analysis |
| Bogacki et al. 2023, RP-NS | 90% recent-popularity distribution, 10% uniform | Tracks global nonstationary destination popularity | TGN/DyRep; TGB datasets | Establishes temporally hard training negatives; global popularity rather than source familiarity |

### Tier 2: evaluation-negative foundations

| Work | Contribution | Boundary |
|---|---|---|
| Poursafaei et al. 2022 | Historical and inductive negative evaluation; shows rankings change under harder negatives | Primarily evaluation, not our training factorial |
| Huang et al. 2023, TGB | Multi-negative MRR; mixed historical/random evaluation | Standard benchmark protocol, not source-specific Recency training |

### Tier 3: architecture/training baselines

| Work | Relevant fact |
|---|---|
| TGAT | Learned functional time encoding; public code uses one random negative per positive with BCE |
| TGN | Memory framework; public code uses one random negative per positive with BCE |
| GraphMixer | Public code defaults to one negative but supports more; not in primary study grid |

### Tier 4: adjacent repeat/explore research

| Work | Relevant fact | Boundary |
|---|---|---|
| Wang et al. 2019, SLRC | Models item-specific time dynamics of repeat consumption and exploration/exploitation balance | Recommender-specific model, not the proposed temporal-GNN factorial |
| Du et al. 2023, TSRec | Uses temporal and sequential repeat patterns | Focuses repeat recommendation, not negative-family x time-ablation interaction |

## Key correction produced by the search

The initial broad idea—train temporal GNNs with historical negatives—is **not novel**. ENS and CurNM directly do this, and CurNM uses source-specific historical neighbors. RP-NS separately shows that temporally hard training negatives can strongly affect temporal-model behavior.

The study remains potentially useful only with a narrower objective:

> Use a deliberately simple, matched training design to estimate whether negative familiarity changes the measured contribution of explicit elapsed-time features for strict first-time links across inactivity regimes.

This is an analysis/mechanism contribution, not a new negative-sampling algorithm.

## Comparison against closest work

| Design element | ENS | CurNM | RP-NS | Proposed study |
|---|---:|---:|---:|---:|
| Training-time hard negatives | Yes | Yes | Yes | Yes |
| Source-specific historical destinations | No/primarily global historical edges | Yes | No | Yes |
| Historical versus nonhistorical extremes at one matched negative | No | No; mixed adaptive pool | No; 90/10 popularity mix | Yes |
| Shared both-pools-exist positive mask | Not identified | Not identified | No | Yes |
| Explicit learned-time versus zero-output factorial | Not identified | Not identified | Not identified | Yes |
| Strict online first-time pair outcome | Not identified | Inductive nodes, not same definition | No | Yes |
| Source-inactivity strata | Temporal proximity in sampling | Temporal-aware selection | Global recency | Yes, as outcome moderator |
| Return and Standard guardrails | General benchmark metrics | Transductive/inductive metrics | Naive/top-N metrics | Yes |

“Not identified” means absent from the reviewed accessible paper/code sections; it is not proof that no appendix or related work contains it.

## Search limitations

- OpenAlex ranked search is structured but not an exhaustive systematic review.
- Only the first 25 records per query were screened.
- Terminology varies across temporal graphs, recommender systems, event prediction, and temporal knowledge graphs.
- Some publisher versions were not openly accessible; arXiv versions and public code were used when available.
- Citation chaining was focused on the closest works rather than exhaustive.
- New papers can appear after the search date.

## Conclusion

The literature is sufficient to reject novelty claims about historical-negative training itself and to refine the study into a controlled mechanism analysis. Before publication, repeat the search in institutional scholarly databases and independently review the final positioning. For Phase 1 design purposes, the closest methods and claim boundaries are now identified.
