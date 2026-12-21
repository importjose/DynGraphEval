#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA_DIR="${DATA_DIR:-$PWD/data}" TGAT_DEVICE="${1:-cpu}"
case "$TGAT_DEVICE" in
    cpu) ;;
    mps) .venv/bin/python -c 'import torch; torch.ones(1, device="mps").cpu()' ;;
    *) exit 2 ;;
esac
unset ZERO_TIME_ENCODER CONSTANT_TIME_INPUT SLURM_JOB_ID TGAT_VALIDATION TGAT_TEST_CACHE
export DATASET=tgbl-wiki SEED=0 EPOCHS=1 PATIENCE=1 TGAT_NEGATIVE_POLICY=nonhistorical
export MAX_TRAIN_EVENTS=10000 MAX_VAL_EVENTS=500 MAX_TEST_EVENTS=500
export DYNGRAPHEVAL_MAX_TRAIN_EVENTS="$MAX_TRAIN_EVENTS" DYNGRAPHEVAL_MAX_VAL_EVENTS="$MAX_VAL_EVENTS"
source hpc/slurm/_common.sh
JOB_REPO_DIR=$(mktemp -d /tmp/dge-bench.XXXXXXXX)
JOB_ID="local-bench-$TGAT_DEVICE-${JOB_REPO_DIR##*.}"
RESULTS_DIR="$DATA_DIR/benchmarks/$JOB_ID"
mkdir -p "$RESULTS_DIR"
export MLFLOW_TRACKING_URI="sqlite:///$RESULTS_DIR/mlflow.db" MLFLOW_EXPERIMENT_NAME=tgat-benchmark
cp -R "$REPO_DIR/src/TGB_TPNet/." "$JOB_REPO_DIR/"
exec 3>&1
SECONDS=0
echo "$TGAT_DEVICE training and validation"
hpc_train tgat
train_seconds=$SECONDS
echo "$TGAT_DEVICE training and validation took ${train_seconds}s. Starting test." >&3
hpc_eval tgat
total=$SECONDS
grep -q "Device: $TGAT_DEVICE" "$RUN_DIR/run.log"
echo "$TGAT_DEVICE train+val ${train_seconds}s, test $((total-train_seconds))s, total ${total}s" | tee "$RUN_DIR/timing.txt" >&3
