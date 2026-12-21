# Experiment protocol

## Temporal information boundary

Every interaction is scored before its own positive outcome updates model state. Information from the current event, future events, and other events at the same timestamp is unavailable while scoring.

Core training uses deterministic canonical batches targeting 200 events. Validation uses the same construction with a target of two events because each positive is paired with 999 negatives. Complete equal-timestamp groups are packed chronologically and never split, so a batch may exceed its target. TGN warmup and test state transitions also target 200 events: every event in a batch shares pre-batch memory, and the batch updates memory only after scoring. This delays visibility of strictly earlier in-batch events but never exposes current or future outcomes. TGAT and GraphMixer use the same training boundaries and optimizer cadence but have no persistent memory bank; their stateless evaluation batching is computational rather than causal.

Historical-neighbor and Recency-candidate lookup still permits only timestamps strictly less than the query timestamp:

\[
t_{history} < t_{query}.
\]

The stream must be sorted by timestamp in training, validation, warmup, and test evaluation. Validation metrics are event-weighted. TGN raw messages are merged in global event-row order; source precedes destination within a single row, so the retained message is from the latest row and destination breaks a same-row self-loop tie. This rule is recorded in provenance. Bounded smoke prefixes extend through the final requested timestamp and record both requested and actual counts. Checkpoints trained under former arbitrary-batch, role-block-message, frozen-C2, or exact-stream protocols are legacy exploratory artifacts. Exact timestamp streaming is reserved for a bounded sensitivity analysis.

## Recency candidate protocols

Every new evaluation reports both protocols with the same checkpoint and scoring code.

### Frozen-candidate Recency

Candidate history contains training and validation interactions only. It never adds test interactions. This measures performance against a fixed pre-test candidate history.

The model itself retains the repository's standard temporal evaluation behavior: stateful models score a test batch before updating memory with its revealed positive events. Therefore, “frozen” refers specifically to the **negative-candidate history**, not frozen model state.

### Online-candidate Recency (primary)

Candidate history starts with training and validation interactions and adds strictly earlier test timestamp groups. It mirrors a streaming deployment where previous outcomes have already been observed. Equal-timestamp and future events remain invisible.

Top-level backward-compatible `recency_*` result keys refer to this online protocol. Full outputs are also stored under `recency_frozen` and `recency_online`.

## Candidate construction

For a positive `(source, destination, time)`:

1. Collect the source's historical destinations allowed by the selected policy.
2. Keep only interactions with timestamp strictly less than the query.
3. Exclude every true destination for that source at the query timestamp.
4. Traverse newest to oldest, retaining unique destinations.
5. Stop at `K=999`; do not randomly fill missing candidates.

An event is excluded from Recency MRR if no candidate remains. Exclusion reasons are:

- `no_prior_source_history`
- `all_prior_destinations_forbidden`

## Required coverage reporting

Each Recency protocol records:

- a hashed JSONL artifact with event index, source, destination, exact timestamp, eligibility/reason, pre-test stratum, candidate IDs/hash, Recency rank, reciprocal rank, and—when Standard evaluation runs—the corresponding Standard rank;
- total test events;
- eligible and excluded events;
- eligibility fraction;
- exclusion-reason counts;
- candidate-count quantiles among eligible events;
- saturation fraction among eligible events at every capped-K point.

The K curves are called **capped-K curves** because events with fewer than K candidates remain in the metric using their available candidates.

## Standard MRR

Standard MRR remains the native TGB metric and uses TGB's candidate set. It is not directly comparable to Recency MRR because candidate distributions differ. The evaluator additionally reports Standard MRR restricted to each Recency eligibility mask under `standard_mrr_matched_recency_eligibility`. This matches positive events, but candidate distributions still differ, so the numerical gap is descriptive rather than a pure model effect.

## Leakage and model selection

Using strictly earlier test interactions in the online protocol is not future leakage: those outcomes are already revealed in a sequential stream. Test metrics, eligibility, widths, or candidate statistics must not be used to select hyperparameters, encoder widths, checkpoints, or stopping epochs. Those decisions use training and validation data only.
