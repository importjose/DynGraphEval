# Documentation policy

Markdown files are the canonical research and protocol documentation.

- [Dissertation direction](dissertation/research-direction.md) proposes the overall research question, validation plan and next decision. [Wikipedia pilot](dissertation/catalog-pilot/README.md) records the exploratory evidence.
- [Phase 3 guide](dissertation/phase-3-research-guide.md) preserves the agreed comparisons.
- `TIME_ENCODING_PAPER_PLAN.md` controls execution order for the time-encoding paper.
- `PHASE1_AUDIT.md` records audit findings and gates.
- `EXPERIMENT_PROTOCOL.md` defines causal history, candidate, and reporting rules.
- `TIME_ENCODER_GUIDE.md` is the maintained implementation guide.
- `RUN_LAYOUT.md` defines artifact storage.
- `RECENCY_EXPLORE_RESEARCH_PLAN.md` defines the proposed inactivity/negative-training study.
- `recency_explore_study/` is the detailed, traceable research record for that study.

`time_encoder_guide.tex` is a publication-oriented snapshot, not an independently authoritative specification. When it is regenerated for a dissertation build, reconcile it against `TIME_ENCODER_GUIDE.md` and record the toolchain. `index.html` is the legacy static project page and must not override protocol or validity classifications in the canonical Markdown and evidence registry.
