#!/usr/bin/env bash
# Short diagnostic using real official UCI validation and test negatives.
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA_DIR="${DATA_DIR:-$PWD/data}" DATASET=tgbl-uci SEED=0 EPOCHS=1 PATIENCE=1
export TGAT_DEVICE=cpu TGAT_VALIDATION_DEVICE=cpu TGAT_RECENT_INDEX=1 TGAT_SCORING=joint
export MAX_TRAIN_EVENTS=2000 MAX_VAL_EVENTS=12 MAX_TEST_EVENTS=12
export DYNGRAPHEVAL_MAX_TRAIN_EVENTS=$MAX_TRAIN_EVENTS DYNGRAPHEVAL_MAX_VAL_EVENTS=$MAX_VAL_EVENTS
export TGAT_STUDY_CONDITION=${1:-A}
case "$TGAT_STUDY_CONDITION" in
    A) model=tgat; export TGAT_NEGATIVE_POLICY=nonhistorical ;;
    D) model=tgat_no_enc; export TGAT_NEGATIVE_POLICY=historical ;;
    *) exit 2 ;;
esac
unset TGAT_TEST_CACHE TGAT_RECOVER_FROM ZERO_TIME_ENCODER CONSTANT_TIME_INPUT MLFLOW_RUN_ID
source hpc/slurm/_common.sh
tmp=$(mktemp -d /tmp/dge-uci.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
JOB_REPO_DIR="$tmp/trainer"
JOB_ID="uci-check-${tmp##*.}"
NEG_CACHE_DIR="$tmp/neg"
mkdir "$NEG_CACHE_DIR"
export MLFLOW_TRACKING_URI="sqlite:///$tmp/mlflow.db" MLFLOW_EXPERIMENT_NAME=uci-check
hpc_train "$model"
hpc_eval "$model"
"$PYTHON" -c 'import sys,json;m=json.load(open(sys.argv[1]));assert m["dataset"]=="tgbl-uci" and m["per_event_artifact"]["n_records"]==24 and m["actual_seed"]==0; print("UCI CPU check passed")' "$RUN_METRICS"
