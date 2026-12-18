# Decision log

This is append-only in spirit. Correct earlier entries with a dated amendment rather than silently replacing the historical rationale.

## 2026-12-17 — Stop elapsed-time binning as the research direction

Decision: preserve existing bin artifacts as exploratory history but do not launch or center further bin-width experiments.

Reason: the research focus moved to Recency ranking, first-time connections, and training-negative design.

## 2026-12-17 — Exclude the special fixed-encoder condition

Decision: primary time intervention is original learned TGAT versus zero time-encoder output.

Reason: the user requested a simpler main question without the special fixed condition.

## 2026-12-17 — Use source inactivity as an analysis axis

Decision: group predictions by strict time since the source's most recent outgoing interaction.

Initial categories: under 1 hour, 1 hour–1 day, 1 day–1 week, 1 week or more, and no history.

Reason: the value of elapsed time may depend on whether the source was recently active or dormant. Categories are reporting labels, not model-input bins.

## 2026-12-17 — Compare negative-family extremes

Decision: compare historical and nonhistorical negatives rather than a 50/50 mixture.

Reason: extremes give a cleaner initial causal contrast and avoid an arbitrary mixture coefficient. Mixtures may be a later trade-off experiment.

## 2026-12-17 — Keep one negative per retained positive

Decision: negative quantity remains one in every condition.

Reason: isolates negative family from negative count and stays close to original TGAT/TGN training practice.

## 2026-12-17 — Make negative pools disjoint

Decision:
- historical negative: previously visited by this source;
- nonhistorical negative: never previously visited by this source;
- both exclude current same-time positives;
- both draw from the same globally strict-prior destination universe.

Reason: prevents the random condition from accidentally containing historical negatives and gives the comparison clear semantics.

## 2026-12-17 — Use a shared both-pools-exist loss mask

Decision: an event contributes loss only when both pools are nonempty. Apply the identical mask to all four conditions and all seeds. Do not use fallback.

Reason: keeps retained positive events identical and avoids changing negative family according to source history availability.

Cost: the training population excludes first source interactions and other sparse cases. This selection must be measured and included in claims.

## 2026-12-17 — Preserve excluded events in graph history

Decision: filter only supervised loss. Do not delete events or repack the historical stream.

Reason: deleting events would change subsequent neighborhoods, novelty labels, source inactivity, and negative-pool membership, creating a different temporal graph.

## 2026-12-17 — Require fresh runs for the final grid

Decision: legacy random runs support exploratory analysis but cannot serve as final A/B cells.

Reason: the new A/B condition is collision-safe, nonhistorical, strict-prior, and trained on the shared mask. It is not the old unrestricted random baseline.

## 2026-12-17 — Primary grid

Decision:

| Condition | Time feature | Negative family |
|---|---|---|
| A | Learned | Nonhistorical |
| B | Zero output | Nonhistorical |
| C | Learned | Historical |
| D | Zero output | Historical |

Seeds 0, 1, 2; 12 fresh runs after explicit approval.

## 2026-12-17 — No job launch during Phase 1

Decision: Phase 1 is documentation, literature positioning, and protocol audit only.

Reason: data support and sampler correctness must be known before compute is authorized.
