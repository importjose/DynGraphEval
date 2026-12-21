#!/usr/bin/env bash
# This diagnostic runs all four measurements on a single GPU allocation.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export DATA_DIR="${1:?}" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TGAT_PROFILE=1 PYTHONUNBUFFERED=1
.venv/bin/python -c 'import torch; print(torch.cuda.get_device_name(0)); assert "A100" in torch.cuda.get_device_name(0)'
for index in 0 1; do
    for condition in A B; do
        echo "=== condition=$condition packed=$index node=$(hostname) ==="
        TGAT_RECENT_INDEX=$index bash scripts/review_smoke.sh "$condition" cuda
    done
done
