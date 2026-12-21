#!/usr/bin/env bash
# Run on the login node. No jobs are submitted unless CPU and data checks pass.
set -euo pipefail
cd "$(dirname "$0")/../.."
export DATA_DIR="${DATA_DIR:-$HOME/dyngrapheval-data}"
unset CONSTANT_TIME_INPUT ZERO_TIME_ENCODER TGAT_NEGATIVE_POLICY TGAT_SCHEDULE_PATH
export TGAT_DEVICE=cuda DATASET=tgbl-wiki SEED=0 SMOKE_EPOCHS=1 SMOKE_PATIENCE=1
export SMOKE_MAX_TRAIN_EVENTS=5000 SMOKE_MAX_VAL_EVENTS=1000 SMOKE_MAX_TEST_EVENTS=500
mkdir -p outputs
.venv/bin/python -c 'import torch, tgb'
DYNGRAPHEVAL_DEPLOYMENT_TEST=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/check_tgat_study.py --datasets-dir "$DATA_DIR/datasets"
for policy in nonhistorical historical; do
    for model in tgat tgat_no_enc; do
        echo "Submitting $model with $policy negatives"
        MODEL="$model" TGAT_NEGATIVE_POLICY="$policy" sbatch --export=ALL \
            --job-name="dge-$model-$policy" hpc/slurm/smoke_phase1.sh
    done
done
