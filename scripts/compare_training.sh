#!/usr/bin/env bash
# Train matched CPU/MPS models, then score both selected checkpoints on CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA_DIR="${DATA_DIR:-$PWD/data}"
export DATASET=tgbl-wiki SEED=0 EPOCHS=3 PATIENCE=3 TGAT_NEGATIVE_POLICY=nonhistorical
export TGAT_SCORING=joint MAX_TRAIN_EVENTS=5000 MAX_VAL_EVENTS=100 MAX_TEST_EVENTS=200
export DYNGRAPHEVAL_MAX_TRAIN_EVENTS="$MAX_TRAIN_EVENTS" DYNGRAPHEVAL_MAX_VAL_EVENTS="$MAX_VAL_EVENTS"
unset ZERO_TIME_ENCODER CONSTANT_TIME_INPUT SLURM_JOB_ID TGAT_VALIDATION TGAT_TEST_CACHE
unset TGAT_RECOVER_FROM TGAT_STUDY_CONDITION MLFLOW_RUN_ID
.venv/bin/python -c 'import torch; torch.ones(1, device="mps").cpu()'
mkdir -p "$DATA_DIR/benchmarks"
pair=$(mktemp -d "$DATA_DIR/benchmarks/paired.XXXXXXXX")
echo "Comparison: $pair"
for device in cpu mps; do
    (
        export TGAT_DEVICE="$device"
        source hpc/slurm/_common.sh
        JOB_REPO_DIR=$(mktemp -d /tmp/dge-pair.XXXXXXXX)
        JOB_ID="local-${pair##*/}-$device"
        RESULTS_DIR="$pair/$device"
        mkdir -p "$RESULTS_DIR"
        export MLFLOW_TRACKING_URI="sqlite:///$RESULTS_DIR/mlflow.db" MLFLOW_EXPERIMENT_NAME=paired-training
        cp -R "$REPO_DIR/src/TGB_TPNet/." "$JOB_REPO_DIR/"
        echo "$device training and validation"
        exec 3>&1
        hpc_train tgat
        grep -q "Device: $device" "$RUN_DIR/run.log"
        echo "$device checkpoint selected. Testing on CPU." >&3
        export TGAT_DEVICE=cpu
        hpc_eval tgat
        echo "$RUN_DIR" > "$pair/$device.path"
    )
done
.venv/bin/python scripts/compare_training.py "$(cat "$pair/cpu.path")" "$(cat "$pair/mps.path")"
