# Phase 1 independent audit

Five read-only reviews covered RNG/reproducibility, intervention parity and causality, metric coverage, repository hygiene, and tests/provenance. This document consolidates their findings and controls the order of corrective work.

## Classification

### Confirmed correctness blockers

1. **Requested seeds did not control training RNG.** Every wrapper launched one vendored run; the trainer used the loop index (`0`) as its seed. Paths and checkpoint names could therefore say `seed1` while training used seed 0. This affected all 12 trainer variants under `models/*/patches/train_link_prediction.py`.
2. **TGAT NoEnc and TGAT FixedEnc were training no-ops.** Both interventions were installed inside the memory-model branch, which TGAT never executes.
3. **NoEnc was not preserved during standalone evaluation.** `hpc/eval.py` loaded NoEnc checkpoints through ordinary TGN/TGAT wrappers without forcing zero encoder output during warmup and scoring. Existing `evidence/results/*_no_enc_*.json` files are invalid evidence for a clean NoEnc condition.
4. **Historical Recency coverage was partial and not directly comparable with Standard MRR.** On tgbl-wiki, 14,469 of 23,621 test positives were eligible (61.25%); 9,152 were excluded (38.75%) under the old train-only history. **Implemented:** both protocols now report complete eligibility/reason/count summaries plus Standard MRR on each eligibility mask.
5. **Historical Recency history was protocol-inconsistent.** Models warmed on train+validation while candidates used train only. **Implemented:** `docs/EXPERIMENT_PROTOCOL.md` freezes two explicit policies—train+validation frozen candidates and strict online-prefix candidates—with equal-timestamp grouping.
6. **Per-event evidence and candidate identity are missing.** Aggregate JSON cannot reconstruct ranks, eligibility, candidate counts, or paired Standard/Recency comparisons. Cache identity omits data, policy, and generator fingerprints.
7. **Causal semantics required correction or explicit protocol constraints.** All core trainers now use deterministic canonical batches targeting 200 events without splitting equal-timestamp groups. TGN updates memory after each canonical batch and explicitly delays earlier in-batch state; TGAT and GraphMixer use the same boundaries without persistent memory. Validation is event-weighted. Legacy arbitrary-batch and exact-stream checkpoints remain exploratory artifacts. Attention re-masks after softmax so fully padded rows contribute zero.
8. **Run provenance is insufficient.** Manifests omit code commit/dirty state, source hash, dataset/split identity, package environment, actual seed, and immutable candidate identity. Baseline and Modal paths are less complete than structured HPC time runs.
9. **Invalid artifacts remain executable and visible as ordinary results.** Analysis/viewer code has no validity registry and can select maxima across legacy or invalid runs.

### Confirmed non-blocking but required before paper analysis

- Validation early stopping uses the earliest 2% of validation events rather than a documented representative subset.
- Validation may introduce node 0 as a padding negative.
- Current K-curves are capped-K curves: events with fewer than K candidates remain included. Flatness may partly reflect candidate saturation.
- TGN first-event message ages use timestamp zero as their reference.
- Resume does not restore all RNG/sampler state, so resumed and uninterrupted training are not equivalent.
- Fresh deterministic-algorithm enforcement is incomplete.
- Checkpoint identity is not always enforced before evaluation.
- Dependencies are not locked; execution environments differ across local/HPC/Modal paths.
- Packaging had conflicting top-level namespace behavior. **Implemented:** the repository is now explicitly non-package, Modal deployment moved under `deploy/`, and HPC setup no longer performs editable install/uninstall.

### Safe cleanup

- Ignore generated caches, run directories, datasets, result outputs, and bytecode while retaining already tracked historical evidence.
- Quarantine legacy results through metadata/registry classification rather than deleting raw JSON. **Implemented:** curated artifacts now live in `evidence/results/` with a validity registry.
- Remove `.DS_Store` from version control in a dedicated cleanup change. **Implemented.**
- Consolidate duplicated trainer/intervention code only after behavioral tests cover the current seams. **Partially implemented:** identical EarlyStopping/evaluation patches now resolve to `models/shared_patches/`; variant-specific trainer overlays remain separate.

### Deferred or risky

- Do not broadly rewrite the vendored TGB/TPNet trainer until seed, intervention, metric, and provenance tests exist.
- Do not delete federated paths merely because they appear orphaned; first establish whether they are supported. Their empty-candidate behavior is currently inconsistent with central wrappers.
- Timestamp units must be verified independently per dataset. **Implemented for `tgbl-wiki` v2:** relative elapsed seconds, based on the official one-month description, raw range `0..2,678,373`, and py-tgb's unchanged timestamp preprocessing. Other datasets remain unresolved.

## Implemented in the first correction pass

- `src/TGB_TPNet/_launch.py` now derives the requested training seed from the wrapper's `run<N>` prefix and exports it to the vendored trainer.
- All 12 trainer patches seed Python/NumPy/Torch through `actual_seed`, serialize it in `args.seed`, and record it in MLflow metadata.
- NoEnc is installed before any TGN/TGAT backbone is constructed.
- FixedEnc is applied after the selected backbone is constructed and fails loudly if no time-encoder parameters are found.
- `hpc/eval.py` forces NoEnc output to zero before model construction, so the same intervention applies to memory warmup and scoring.
- `tests/test_phase1_correctness.py` guards seed propagation and intervention placement/evaluation parity.

These changes do **not** rehabilitate historical mislabeled seed or NoEnc results. They only make future runs eligible after all remaining protocol/provenance gates pass.

## Ordered remaining work

1. Define the Recency history and equal-timestamp protocol; add synthetic candidate tests.
2. Save full coverage accounting (`n_test`, eligible/excluded counts and reasons, candidate-count distribution) and rename current curves to capped-K.
3. Preserve per-event ranks/candidates and add matched-event Standard versus Recency reporting.
4. Version and fingerprint candidate caches; fingerprint dataset tensors and splits.
5. Add immutable attempt manifests with requested/actual seed, code/dirty/source hashes, environment, dataset, checkpoint, and validity fields.
6. Add a validity-aware experiment registry and make all viewers/analyses exclude invalid or unresolved attempts by default.
7. Complete behavioral integration tests for canonical batch packing, delayed TGN state, padding rows, validation sampling, and resume RNG state. Batch packing and padding now have CPU regression tests; a fresh GPU smoke is required after protocol changes.
8. Run tiny seeds 0/1 GPU smoke tests for TGN, TGAT, and GraphMixer before any multi-seed sweep.
9. Only then consolidate duplicated code and perform repository/package cleanup.
