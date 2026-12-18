#!/usr/bin/env bash
#SBATCH --job-name=dge-recency-audit
#SBATCH --partition=shortq7
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=outputs/%x_%j.out
#SBATCH --error=outputs/%x_%j.out
#SBATCH --export=ALL

# CPU-only Phase 2 audit. This does not load a model or train anything.
set -euo pipefail
REPO_DIR="$(cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" && pwd)"
source "$REPO_DIR/hpc/slurm/_common.sh"

DATASET="${DATASET:-tgbl-wiki}"
OUTPUT_DIR="$DATA_DIR/recency_explore_audit/$DATASET"

"$PYTHON" "$REPO_DIR/scripts/analyze_recency_inactivity.py" \
  --dataset "$DATASET" \
  --datasets-dir "$DATASETS_DIR" \
  --batch-target 200 \
  --output-dir "$OUTPUT_DIR"
