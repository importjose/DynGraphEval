#!/usr/bin/env bash
# One full local training and test run. Keep the calling terminal open.
set -euo pipefail
# Preserve comparability with the existing 12-run study.
export TGAT_DEVICE="${TGAT_DEVICE:-cpu}"
export TGAT_VALIDATION_DEVICE="$TGAT_DEVICE"
case "$TGAT_DEVICE" in
    cpu) export TGAT_SCORING=legacy; prefix=local-full ;;
    hybrid)
        [[ "${1:-}" != --resume ]] || { echo "Resume requires CPU" >&2; exit 2; }
        export TGAT_DEVICE=cpu TGAT_VALIDATION_DEVICE=mps TGAT_SCORING=joint
        export MLFLOW_EXPERIMENT_NAME=dyngrapheval-hybrid-joint
        prefix=local-hybrid
        ;;
    mps)
        [[ "${1:-}" != --resume ]] || { echo "Resume requires CPU" >&2; exit 2; }
        export TGAT_SCORING=joint MLFLOW_EXPERIMENT_NAME=dyngrapheval-mps-joint
        prefix=local-mps
        ;;
    *) echo "Use DEVICE=cpu, mps or hybrid" >&2; exit 2 ;;
esac
export TGAT_VALIDATION="${TGAT_VALIDATION:-stratified5}"
case "$TGAT_VALIDATION" in
    full|stratified5) ;;
    *) echo "Use full or stratified5 for validation" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
export DATA_DIR="${DATA_DIR:-$PWD/data}" DATASET=tgbl-wiki
export SEED=0 EPOCHS=50 PATIENCE=5 TGAT_NEGATIVE_POLICY=nonhistorical
unset ZERO_TIME_ENCODER CONSTANT_TIME_INPUT SLURM_JOB_ID SLURM_ARRAY_JOB_ID
unset MAX_TRAIN_EVENTS MAX_VAL_EVENTS MAX_TEST_EVENTS TGAT_SCHEDULE_PATH
unset DYNGRAPHEVAL_MAX_TRAIN_EVENTS DYNGRAPHEVAL_MAX_VAL_EVENTS
unset TGAT_RECOVER_FROM TGAT_STUDY_CONDITION
condition=A
model=tgat
if [[ "${1:-}" == --tracked ]]; then
    [[ $# == 3 && "$2" =~ ^[ABCD]$ && "$3" =~ ^[012]$ ]] || exit 2
    condition="$2"
    export TGAT_STUDY_CONDITION="$condition" SEED="$3"
    case "$condition" in B|D) model=tgat_no_enc ;; esac
    case "$condition" in C|D) export TGAT_NEGATIVE_POLICY=historical ;; esac
elif [[ $# -gt 0 ]]; then
    [[ "$1" == --resume && $# == 2 && "$2" == local-full-A-* && "$2" != */* ]] || exit 2
    export TGAT_RECOVER_FROM="$DATA_DIR/runs/tgbl-wiki/tgat/seed0/$2"
    [[ -f "$TGAT_RECOVER_FROM/sampling.json" ]] || { echo "No saved schedule for $2"; exit 2; }
fi
source hpc/slurm/_common.sh
if [[ "$TGAT_VALIDATION_DEVICE" == mps ]]; then
    "$PYTHON" -c 'import torch; torch.ones(1, device="mps").cpu()'
fi
JOB_REPO_DIR=$(mktemp -d /tmp/dge-tgat.XXXXXXXX)
JOB_ID="${prefix}-${condition}-${JOB_REPO_DIR##*/}"
cp -R "$REPO_DIR/src/TGB_TPNet/." "$JOB_REPO_DIR/"
echo "TGAT $condition, seed $SEED, 50 epochs, train=$TGAT_DEVICE, validation/test=$TGAT_VALIDATION_DEVICE, scoring=$TGAT_SCORING, validation=$TGAT_VALIDATION. Ctrl+C stops this job."
trap 'exit 130' INT
trap 'exit 143' TERM
hpc_train "$model"
export TGAT_TEST_CACHE="$RUN_DIR/test-scores.sqlite"
export TGAT_DEVICE="$TGAT_VALIDATION_DEVICE"
hpc_eval "$model"
if [[ -n "${TGAT_STUDY_CONDITION:-}" ]]; then
    "$PYTHON" scripts/study_tracking.py results "$RUN_DIR" "$DATASETS_DIR"
fi
