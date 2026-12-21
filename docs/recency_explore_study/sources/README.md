# Source manifest

Accessed: 2026-12-17 UTC.

## Paper metadata snapshots

The `arxiv_*.xml` files are snapshots from the arXiv API. They preserve titles, authors, versions, abstracts, and canonical links used during the initial review.

| Work | arXiv | Local metadata |
|---|---|---|
| Inductive Representation Learning on Temporal Graphs (TGAT) | https://arxiv.org/abs/2002.07962 | `arxiv_2002_07962.xml` |
| Temporal Graph Networks for Deep Learning on Dynamic Graphs | https://arxiv.org/abs/2006.10637 | `arxiv_2006_10637.xml` |
| Do We Really Need Complicated Model Architectures For Temporal Networks? | https://arxiv.org/abs/2302.11636 | `arxiv_2302_11636.xml` |
| Towards Better Evaluation for Dynamic Link Prediction | https://arxiv.org/abs/2207.10128 | `arxiv_2207_10128.xml` |
| Temporal Graph Benchmark for Machine Learning on Temporal Graphs | https://arxiv.org/abs/2307.01026 | `arxiv_2307_01026.xml` |
| Temporal Graph Models Fail to Capture Global Temporal Dynamics | https://arxiv.org/abs/2309.15730 | `arxiv_2309_15730.xml` |
| Curriculum Negative Mining For Temporal Networks | https://arxiv.org/abs/2407.17070 | `arxiv_2407_17070.xml` |

HTML rendering used for initial full-text searching: `https://ar5iv.labs.arxiv.org/html/<arxiv-id>`. HTML files were treated as temporary reading aids and were not added to the repository.

## Structured search snapshot

`openalex_search_2026-12-17.json.gz` stores the complete API response for six documented queries: 150 ranked records and 140 unique works. Screening and limitations are recorded in `../06_STRUCTURED_LITERATURE_SEARCH.md`.

## Original code versions inspected

| Project | Repository | Commit inspected |
|---|---|---|
| TGAT | https://github.com/StatsDLMathsRecomSys/Inductive-representation-learning-on-temporal-graphs | `66b2ccdd6d466f342900d8837c21224a49eda7e5` |
| TGN | https://github.com/twitter-research/tgn | `d55bbe678acabb9fc3879c408fd1f2e15919667c` |
| GraphMixer | https://github.com/CongWeilin/GraphMixer | `c84f1e0bee4eed848872a966b8166d741e240713` |
| ENS | https://github.com/qqaazxddrr/ENS | `c28bc9e3fa9de8288bb5d00412200647d529f7f5` |

Files inspected:
- TGAT: `learn_edge.py`.
- TGN: `train_self_supervised.py`.
- GraphMixer: `train.py`, `link_pred_train_utils.py`, `data_process_utils.py`, `model.py`.

Raw third-party source files are not vendored here. Findings and exact commits are recorded in `../01_LITERATURE_AND_PRIOR_ART.md`.

## Local implementation evidence

Primary files:
- `evaluate/negative_sampler.py`
- `evaluate/evaluator.py`
- `src/TGB_TPNet/utils/utils.py`
- `src/TGB_TPNet/utils/metrics.py`
- `src/TGB_TPNet/utils/load_configs.py`
- `models/tgat/patches/train_link_prediction.py`
- `models/tgat/tgat_components.py`

Run evidence:
- `runs/tgbl-wiki/tgat/seed0/4956263/`
- `runs/tgbl-wiki/tgat_no_enc/seed0/4956266/`

Repository commit observed during audit: `0b375c34861b15f77f07566cc6f6e85573c4b4cf`, dirty tree. Run-specific source-tree hashes and manifests take precedence for result provenance.

## Evidence-quality labels

- **Paper statement:** supported by paper text.
- **Original-code observation:** supported by the public code at the recorded commit.
- **Local-code observation:** supported by this repository's current working tree.
- **Run observation:** supported by a stored artifact/log, subject to artifact validity classification.
- **Interpretation:** reasoned implication; not a direct source statement.
- **Open:** not yet verified.
