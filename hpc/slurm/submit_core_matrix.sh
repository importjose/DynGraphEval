#!/usr/bin/env bash
# Submit the locked 11-cell core matrix. Run from the repository root on Athene.
set -euo pipefail
: "${DATA_DIR:?Set DATA_DIR}"
DATASET="${DATASET:-tgbl-wiki}"
SEEDS="${SEEDS:-0}"
if [[ -n "${MODELS_OVERRIDE:-}" ]]; then
  read -r -a MODELS <<< "$MODELS_OVERRIDE"
else
  MODELS=(
    tgn tgn_fixed_enc tgn_constant_input tgn_no_enc
    tgat tgat_fixed_enc tgat_constant_input tgat_no_enc
    graphmixer graphmixer_constant_input graphmixer_no_enc
  )
fi

mkdir -p "$DATA_DIR/matrix_manifests"
receipt="$DATA_DIR/matrix_manifests/core_${DATASET}_$(date -u +%Y%m%dT%H%M%SZ).tsv"
printf 'dataset\tvariant\tseed\tjob_id\n' > "$receipt"
for seed in $SEEDS; do
  for model in "${MODELS[@]}"; do
    output=$(sbatch --export="ALL,DATA_DIR=$DATA_DIR,DATASET=$DATASET,SEED=$seed" \
      "hpc/slurm/train_${model}.sh")
    job_id=${output##* }
    printf '%s\t%s\t%s\t%s\n' "$DATASET" "$model" "$seed" "$job_id" | tee -a "$receipt"
  done
done
echo "Matrix submission receipt: $receipt"
