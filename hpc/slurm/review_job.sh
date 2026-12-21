#!/usr/bin/env bash
# Resource selection, output paths and account are set by submit_review.sh.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export TGAT_STUDY_CONDITION=$1 SEED=$2 DATA_DIR=$3 DATASET=tgbl-review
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
export MLFLOW_TRACKING_URI="sqlite:///$run/mlflow.db" MLFLOW_EXPERIMENT_NAME=dyngrapheval-review
phase=train
echo "$phase" > "$run/status"
hpc_train "$model"
phase=test
echo "$phase" > "$run/status"
hpc_eval "$model"
phase=export
echo "$phase" > "$run/status"
"$PYTHON" scripts/review_tracking.py export "$run"
