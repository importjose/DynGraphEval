#!/usr/bin/env bash
#SBATCH --job-name=dge-reeval
#SBATCH --partition=shortq7
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/%x_%j.out
#SBATCH --error=outputs/%x_%j.out
#SBATCH --export=ALL
# Re-evaluate one existing checkpoint under the new frozen+online protocol.
# sbatch --export=ALL,MODEL=tgn,SEED=0,CHECKPOINT=/abs/run0.pkl hpc/slurm/smoke_reeval.sh
set -euo pipefail
REPO_DIR="$(cd "$SLURM_SUBMIT_DIR" && pwd)"
source "$REPO_DIR/hpc/slurm/_common.sh"
MODEL="${MODEL:?Set MODEL}"
CHECKPOINT="${CHECKPOINT:?Set absolute CHECKPOINT path}"
[[ -f "$CHECKPOINT" ]] || { echo "Checkpoint not found: $CHECKPOINT" >&2; exit 2; }

RUN_DIR="$DATA_DIR/runs/$DATASET/${MODEL}_reeval/seed${SEED}/${JOB_ID}"
mkdir -p "$RUN_DIR"
"$PYTHON" "$REPO_DIR/hpc/eval.py" \
    --model "$MODEL" --checkpoint "$CHECKPOINT" \
    --output "$RUN_DIR/metrics.json" --dataset "$DATASET" --seed "$SEED" \
    --datasets_dir "$DATASETS_DIR" --results_dir "$RESULTS_DIR" \
    --neg_cache_dir "$NEG_CACHE_DIR" 2>&1 | tee -a "$RUN_DIR/run.log"
echo "[done] Re-evaluation smoke complete: $RUN_DIR"
