#!/usr/bin/env bash
# One local integration check. Select complete timestamp groups and never publish study results.
set -euo pipefail
cd "$(dirname "$0")/.."
condition=${1:-A}
case "$condition" in
    A|C) model=tgat ;;
    B|D) model=tgat_no_enc ;;
    *) echo 'Use CONDITION=A, B, C or D' >&2; exit 2 ;;
esac
export TGAT_DEVICE=cpu
case "${2:-cpu}" in
    cuda) export TGAT_DEVICE=cuda TGAT_VALIDATION_DEVICE=cuda ;;
    cpu) export TGAT_VALIDATION_DEVICE=cpu ;;
    hybrid)
        .venv/bin/python -c 'import torch; torch.ones(1, device="mps").cpu()'
        export TGAT_VALIDATION_DEVICE=mps ;;
    *) echo 'Use DEVICE=cpu, cuda or hybrid' >&2; exit 2 ;;
esac
export TGAT_NEGATIVE_POLICY=nonhistorical
case "$condition" in C|D) export TGAT_NEGATIVE_POLICY=historical ;; esac
export DATA_DIR="${DATA_DIR:-$PWD/data}" DATASET=tgbl-review SEED=0 EPOCHS=1 PATIENCE=1
export TGAT_SCORING=joint PYTHONUNBUFFERED=1
# A limit of one expands to the entire first day of that split.
export MAX_TRAIN_EVENTS=10000 MAX_VAL_EVENTS=1 MAX_TEST_EVENTS=1
export DYNGRAPHEVAL_MAX_TRAIN_EVENTS="$MAX_TRAIN_EVENTS" DYNGRAPHEVAL_MAX_VAL_EVENTS="$MAX_VAL_EVENTS"
unset ZERO_TIME_ENCODER CONSTANT_TIME_INPUT SLURM_JOB_ID SLURM_ARRAY_JOB_ID
unset TGAT_RECOVER_FROM TGAT_STUDY_CONDITION TGAT_TEST_CACHE MLFLOW_RUN_ID
source hpc/slurm/_common.sh
JOB_REPO_DIR=$(mktemp -d /tmp/dge-review.XXXXXXXX)
JOB_ID="local-review-smoke-$condition-${JOB_REPO_DIR##*.}"
RESULTS_DIR="$DATA_DIR/benchmarks/$JOB_ID"
NEG_CACHE_DIR="$RESULTS_DIR/neg_cache"
mkdir -p "$NEG_CACHE_DIR"
export MLFLOW_TRACKING_URI="sqlite:///$RESULTS_DIR/mlflow.db" MLFLOW_EXPERIMENT_NAME=review-smoke
cp -R "$REPO_DIR/src/TGB_TPNet/." "$JOB_REPO_DIR/"
exec 3>&1
echo "Review $condition, one $TGAT_DEVICE training epoch. Validation and test on $TGAT_VALIDATION_DEVICE."
hpc_train "$model"
if [[ ${TGAT_PROFILE:-} == 1 ]]; then
    tr '\r' '\n' < "$RUN_DIR/run.log" | grep -E '\[profile\]|Train done|Val done' >&3
    _cleanup_job_repo
    exit 0
fi
echo "Training and validation completed. Testing the saved checkpoint." >&3
export TGAT_DEVICE="$TGAT_VALIDATION_DEVICE"
hpc_eval "$model"
"$PYTHON" - "$RUN_METRICS" <<'PY'
import json, sys, os
from pathlib import Path
m = json.loads(Path(sys.argv[1]).read_text())
if (m["dataset"] != "tgbl-review" or m["tgat_scoring"] != "joint"
        or m["test_device"] != os.environ["TGAT_DEVICE"]
        or not m["dataset_identity"]["product_offset"]
        or m["per_event_artifact"]["n_records"] != 2*m["evaluator_config"]["actual_event_counts"]["test"]):
    raise RuntimeError("Review smoke output validation failed")
PY
echo "Review $condition passed. Diagnostic output only: $RUN_METRICS" >&3
