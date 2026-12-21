# Novelty and claim boundaries

## Current candidate contribution

The study is not about inventing historical negative sampling. Its candidate contribution is a controlled analysis of whether negative familiarity changes the utility of explicit elapsed-time features for strict first-time links, and whether that interaction varies with source inactivity.

The design adds interpretability through:

- disjoint source-historical and source-nonhistorical negative pools;
- identical retained positive events across conditions;
- matched one-negative training quantity;
- learned-time versus zero-time intervention;
- strict first-time-pair outcomes;
- source inactivity categories;
- Return and Standard-performance guardrails.

## Claims currently supportable only as motivation

Based on seed-0 evidence:

> Explicit TGAT time features are associated with higher Online Recency MRR in both pre-test Return and pre-test Explore strata.

Do not yet say:

> Time features help Explore more than Return.

The observed differences are +0.1200 and +0.1013, but no paired multi-seed or source-cluster uncertainty analysis has established that their difference is reliable.

## Claims the experiment could support

If the design and evidence succeed:

1. Historical versus nonhistorical negative training changes strict Explore ranking on the shared training population.
2. The measured time-feature advantage changes with negative family.
3. The measured advantage varies across prespecified source-inactivity regimes.
4. These effects coexist with, or trade off against, Return and Standard performance.

All claims must be limited to:
- the implementation tested;
- the dataset(s) tested;
- the restricted loss-eligible training population;
- the evaluation candidate protocol used.

## Claims the experiment cannot support by itself

- The model understands time semantically.
- Explicit time is the only temporal signal.
- Historical negatives force the model to use time.
- Explore ranking equals open-world discovery or recommendation retrieval.
- One dataset establishes universal temporal behavior.
- More historical training negatives are always better.
- A result on an already inspected test set is untouched confirmation.

## Threats to validity

### Selection from shared loss filtering

Requiring both pools removes cold-start and sparse-history positives. This improves experimental comparability but changes the training population. Report the retained fraction and composition; never generalize directly to excluded events without qualification.

### Negative semantics

A sampled negative is an unobserved edge at that timestamp, not necessarily a true negative in the real world. It may occur later. Future interactions must not be used to clean the pool.

### Destination availability

Restricting to globally strict-prior destinations avoids offering a destination before its first observed appearance. This differs from many standard random samplers and must be treated as part of the intervention design.

### Candidate-size confounding

Recency candidate counts vary by source activity and inactivity. Report counts and stratified diagnostics. Do not infer that inactivity itself causally changes model quality solely from raw subgroup MRR.

### Multiple use of test data

The test set has already informed the hypothesis. The first study is exploratory. Confirmation needs a separately held-out dataset or stream after freezing the protocol.

## Current novelty status

**Bounded study distinction identified; algorithmic novelty rejected.** ENS, CurNM, and RP-NS establish training-time temporal hard negatives, and CurNM establishes source-specific historical-neighbor pools. The proposed sampler is not novel. The reviewed works did not identify the same matched learned-time-versus-zero-time factorial analysis with strict first-time links and source-inactivity strata; this is the candidate study contribution, not a definitive first-ever claim.

Required before a paper-level novelty statement:

1. Search scholarly databases using documented queries.
2. Screen titles/abstracts and record inclusion decisions.
3. Read full methods for close matches.
4. Compare exact negative pools, eligibility, temporal ablations, and outcomes.
5. Have the final positioning independently reviewed.

## Safe professor-ready statement

> Historical negative sampling is established prior work. Our proposed study asks a narrower mechanistic question: whether training against familiar rather than unfamiliar alternatives changes the contribution of explicit elapsed-time features to first-time connection ranking across source-inactivity regimes.
