#!/usr/bin/env bash
# Exercise the same isolated train/evaluate path as Slurm with smaller prefixes.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${TGAT_DEVICE:-cpu}" in
    cpu|mps) export TGAT_VALIDATION_DEVICE="${TGAT_DEVICE:-cpu}" ;;
    hybrid)
        .venv/bin/python -c 'import torch; torch.ones(1, device="mps").cpu()'
        export TGAT_DEVICE=cpu TGAT_VALIDATION_DEVICE=mps TGAT_SCORING=joint
        ;;
    *) echo "Use cpu, mps or hybrid" >&2; exit 2 ;;
esac
export TGAT_DEVICE="${TGAT_DEVICE:-cpu}" DATA_DIR="${DATA_DIR:-$PWD/data}"
export DATASET=tgbl-wiki SEED=0 EPOCHS=1 PATIENCE=1
export MAX_TRAIN_EVENTS=1000 MAX_VAL_EVENTS=20 MAX_TEST_EVENTS=20
export DYNGRAPHEVAL_MAX_TRAIN_EVENTS="$MAX_TRAIN_EVENTS" DYNGRAPHEVAL_MAX_VAL_EVENTS="$MAX_VAL_EVENTS"
unset ZERO_TIME_ENCODER CONSTANT_TIME_INPUT SLURM_JOB_ID
exec 3>&1
for policy in nonhistorical historical; do
    for model in tgat tgat_no_enc; do
        (
            export TGAT_NEGATIVE_POLICY="$policy"
            source hpc/slurm/_common.sh
            JOB_REPO_DIR=$(mktemp -d /tmp/dge-tgat.XXXXXXXX)
            JOB_ID="local-${JOB_REPO_DIR##*/}"
            cp -R "$REPO_DIR/src/TGB_TPNet/." "$JOB_REPO_DIR/"
            train_device="$TGAT_DEVICE"
            hpc_train "$model"
            grep -q "Device: $train_device" "$RUN_DIR/run.log"
            if [[ "$TGAT_VALIDATION_DEVICE" == mps ]]; then
                grep -q "Validation device: mps" "$RUN_DIR/run.log"
            fi
            export TGAT_DEVICE="$TGAT_VALIDATION_DEVICE"
            hpc_eval "$model"
            grep -q "test_device.*$TGAT_DEVICE" "$RUN_METRICS"
            echo "Passed $model $policy (train=$train_device, validation/test=$TGAT_DEVICE)" >&3
        )
    done
done
