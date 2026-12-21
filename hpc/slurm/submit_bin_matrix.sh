#!/usr/bin/env bash
# Submit elapsed-time bin experiments: 3 architectures x 4 widths x requested seeds.
set -euo pipefail
: "${DATA_DIR:?Set DATA_DIR}"
DATASET="${DATASET:-tgbl-wiki}"
SEEDS="${SEEDS:-0}"
GRANULARITIES=(hour day week month)
MODELS=(tgn tgat graphmixer)

mkdir -p "$DATA_DIR/matrix_manifests"
receipt="$DATA_DIR/matrix_manifests/bins_${DATASET}_$(date -u +%Y%m%dT%H%M%SZ).tsv"
printf 'dataset\tarchitecture\tgranularity\tseed\tjob_id\n' > "$receipt"

for seed in $SEEDS; do
  for model in "${MODELS[@]}"; do
    for granularity in "${GRANULARITIES[@]}"; do
      script="hpc/slurm/train_${model}_time_scale.sh"
      if [[ "$model" == tgn ]]; then
        output=$(sbatch --partition=longq7-eng --exclude=nodegpu039 \
          --gres=gpu:a100:1 --time=18:00:00 \
          --export="ALL,DATA_DIR=$DATA_DIR,DATASET=$DATASET,SEED=$seed,GRANULARITY=$granularity" \
          "$script")
      else
        output=$(sbatch \
          --export="ALL,DATA_DIR=$DATA_DIR,DATASET=$DATASET,SEED=$seed,GRANULARITY=$granularity" \
          "$script")
      fi
      job_id=${output##* }
      printf '%s\t%s\t%s\t%s\t%s\n' \
        "$DATASET" "$model" "$granularity" "$seed" "$job_id" | tee -a "$receipt"
    done
  done
done

echo "Bin-matrix submission receipt: $receipt"
