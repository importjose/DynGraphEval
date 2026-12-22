#!/usr/bin/env bash
# Shared TGAT worker for submit_review.sh and scripts.submit_comment.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
mode=${6:-review}
case "$mode" in
    uci-pilot|uci-full) DATASET=tgbl-uci ;;
    review) DATASET=tgbl-review ;;
    comment-pilot|comment-full) DATASET=tgbl-comment ;;
    *) exit 2 ;;
esac
export TGAT_STUDY_CONDITION=$1 SEED=$2 DATA_DIR=$3 DATASET
case $1 in
    A|C) model=tgat ;;
    B|D) model=tgat_no_enc ;;
    *) exit 2 ;;
esac
case $1 in
    A|B) export TGAT_NEGATIVE_POLICY=nonhistorical ;;
    C|D) export TGAT_NEGATIVE_POLICY=historical ;;
esac
export TGAT_RECENT_INDEX=1
unset TGAT_PROFILE
export EPOCHS=50 PATIENCE=5 TGAT_VALIDATION=stratified5 TGAT_SCORING=joint
export TGAT_DEVICE=cuda TGAT_VALIDATION_DEVICE=cuda PYTHONUNBUFFERED=1 DGE_REVIEW_HPC=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1
unset MAX_TRAIN_EVENTS MAX_VAL_EVENTS MAX_TEST_EVENTS TGAT_SCHEDULE_PATH MLFLOW_RUN_ID
unset DYNGRAPHEVAL_MAX_TRAIN_EVENTS DYNGRAPHEVAL_MAX_VAL_EVENTS TGAT_RECOVER_FROM
unset TGAT_TEST_CACHE ZERO_TIME_ENCODER CONSTANT_TIME_INPUT MLFLOW_EXPERIMENT_ID
if [[ $mode == uci-pilot ]]; then
    export EPOCHS=1 PATIENCE=1 MAX_TRAIN_EVENTS=2000 MAX_VAL_EVENTS=12 MAX_TEST_EVENTS=12
    export DYNGRAPHEVAL_MAX_TRAIN_EVENTS=$MAX_TRAIN_EVENTS DYNGRAPHEVAL_MAX_VAL_EVENTS=$MAX_VAL_EVENTS
elif [[ $mode == comment-pilot ]]; then
    export EPOCHS=1 PATIENCE=1 MAX_TRAIN_EVENTS=100000 MAX_VAL_EVENTS=1000 MAX_TEST_EVENTS=1000
    export DYNGRAPHEVAL_MAX_TRAIN_EVENTS=$MAX_TRAIN_EVENTS DYNGRAPHEVAL_MAX_VAL_EVENTS=$MAX_VAL_EVENTS
fi
source hpc/slurm/_common.sh
run="$DATA_DIR/runs/$DATASET/$model/seed$SEED/${SLURM_JOB_ID:?}"
mkdir -p "$(dirname "$run")"
mkdir "$run"
phase=setup
scratch=""
finish() {
    code=$?
    if ((code)); then
        echo "FAILED $phase exit=$code job=$JOB_ID" | tee "$run/status" >&2
        if [[ -f $RUN_MANIFEST ]]; then
            "$PYTHON" scripts/provenance.py fail --manifest "$RUN_MANIFEST" --exit-code "$code" || true
        fi
    else
        echo COMPLETE > "$run/status"
    fi
    if [[ -n $scratch ]]; then rm -rf "$scratch"; fi
    exit "$code"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
echo "$phase" > "$run/status"
[[ $(git rev-parse HEAD) == "$5" ]] || { echo "Checkout changed since submission" >&2; exit 1; }
echo "Compiled recent neighbor index: $TGAT_RECENT_INDEX (training, validation and testing)"
echo "Job $JOB_ID, host $(hostname), partition $SLURM_JOB_PARTITION, account ${SLURM_JOB_ACCOUNT:-default}, commit $5"
"$PYTHON" - "$4" <<'PY'
import sys, torch
device = torch.cuda.get_device_name(0)
print("Allocated GPU", device)
if sys.argv[1].lower() not in device.lower():
    raise RuntimeError(f"Expected {sys.argv[1]}, got {device}")
torch.ones(1, device="cuda:0")
PY
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/dge-review-XXXXXXXX")
JOB_REPO_DIR="$scratch/trainer"
NEG_CACHE_DIR="$scratch/negative-cache"
mkdir "$NEG_CACHE_DIR"
export MLFLOW_TRACKING_URI="sqlite:///$run/mlflow.db" MLFLOW_EXPERIMENT_NAME=dyngrapheval-$mode
if [[ $mode != review ]]; then
    echo "$mode" > "$run/mode"
    echo "$1$2" > "$run/${mode%-*}_cell"
    if [[ $mode == comment-pilot ]]; then
        exec 9>"$DATASETS_DIR/tgbl_comment/.pilot.lock"
        flock -n 9 || { echo "Another Comment pilot is active" >&2; exit 1; }
    fi
    echo "Starting $mode, job $JOB_ID, $TGAT_STUDY_CONDITION$SEED"
fi
if [[ $mode == review || $mode == uci-* ]]; then
    "$PYTHON" scripts/run_space.py "$DATA_DIR" "$mode" 1
fi
phase=train
echo "$phase" > "$run/status"
hpc_train "$model"
phase=test
echo "$phase" > "$run/status"
hpc_eval "$model"
phase=export
echo "$phase" > "$run/status"
if [[ $mode == review ]]; then
    "$PYTHON" scripts/review_tracking.py export "$run"
else
    "$PYTHON" -c 'import sys; from pathlib import Path; from scripts.submit_comment import verify; verify(Path(sys.argv[1]), *sys.argv[2:])' \
        "$run" "$1$2" "${mode#*-}" "${mode%-*}"
fi
