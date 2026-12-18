#!/usr/bin/env bash
#SBATCH --job-name=dge-smoke
#SBATCH --partition=shortq7
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/%x_%j.out
#SBATCH --error=outputs/%x_%j.out
#SBATCH --export=ALL
#
# One-epoch Phase 1 smoke gate. Submit one job per model/seed, for example:
#   sbatch --export=ALL,MODEL=tgn,SEED=0 hpc/slurm/smoke_phase1.sh
#   sbatch --export=ALL,MODEL=tgn,SEED=1 hpc/slurm/smoke_phase1.sh
set -euo pipefail
REPO_DIR="$(cd "$SLURM_SUBMIT_DIR" && pwd)"
source "$REPO_DIR/hpc/slurm/_common.sh"

MODEL="${MODEL:?Set a supported core-matrix model}"
case "$MODEL" in
    tgn|tgn_fixed_enc|tgn_constant_input|tgn_no_enc|\
    tgat|tgat_fixed_enc|tgat_constant_input|tgat_no_enc|\
    graphmixer|graphmixer_constant_input|graphmixer_no_enc) ;;
    *) echo "Unsupported smoke MODEL=$MODEL" >&2; exit 2 ;;
esac
EPOCHS="${SMOKE_EPOCHS:-1}"
PATIENCE="${SMOKE_PATIENCE:-1}"
MAX_TEST_EVENTS="${SMOKE_MAX_TEST_EVENTS:-500}"
MAX_TRAIN_EVENTS="${SMOKE_MAX_TRAIN_EVENTS:-5000}"
MAX_VAL_EVENTS="${SMOKE_MAX_VAL_EVENTS:-1000}"
export DYNGRAPHEVAL_MAX_TRAIN_EVENTS="$MAX_TRAIN_EVENTS"
export DYNGRAPHEVAL_MAX_VAL_EVENTS="$MAX_VAL_EVENTS"

hpc_train "$MODEL"
hpc_eval "$MODEL"
echo "[done] Phase 1 smoke complete: model=$MODEL seed=$SEED run=$JOB_ID"
