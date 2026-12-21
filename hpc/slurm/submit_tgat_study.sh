#!/usr/bin/env bash
# Full training is separate from smoke submission and requires reviewed job IDs.
set -euo pipefail
export TGAT_VALIDATION="${TGAT_VALIDATION:-full}"
case "$TGAT_VALIDATION" in
    full|stratified5) ;;
    *) echo "Use full or stratified5 for validation" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/../.."
export DATA_DIR="${DATA_DIR:-$HOME/dyngrapheval-data}" DATASET=tgbl-wiki
export EPOCHS=50 PATIENCE=5 TGAT_DEVICE=cuda
unset CONSTANT_TIME_INPUT ZERO_TIME_ENCODER TGAT_SCHEDULE_PATH
unset MAX_TRAIN_EVENTS MAX_VAL_EVENTS MAX_TEST_EVENTS
unset DYNGRAPHEVAL_MAX_TRAIN_EVENTS DYNGRAPHEVAL_MAX_VAL_EVENTS
case "${1:-}" in
    --plan) ;;
    --submit)
        [[ $# == 5 ]] || { echo "Expected A B C D smoke job IDs" >&2; exit 2; }
        manifests=()
        models=(tgat tgat_no_enc tgat tgat_no_enc)
        for id in "${@:2}"; do
            [[ "$id" =~ ^[0-9]+$ ]] || exit 2
            model="${models[${#manifests[@]}]}"
            manifests+=("$DATA_DIR/runs/$DATASET/$model/seed0/$id/manifest.json")
        done
        .venv/bin/python scripts/check_tgat_study.py --manifests "${manifests[@]}" --require-current
        .venv/bin/python scripts/check_tgat_study.py --datasets-dir "$DATA_DIR/datasets"
        mkdir -p outputs
        ;;
    *) echo "Use --plan or --submit A B C D" >&2; exit 2 ;;
esac

for seed in 0 1 2; do
    for policy in nonhistorical historical; do
        for model in tgat tgat_no_enc; do
            echo "$model $policy seed=$seed epochs=$EPOCHS validation=$TGAT_VALIDATION"
            if [[ "$1" == --submit ]]; then
                SEED="$seed" TGAT_NEGATIVE_POLICY="$policy" sbatch --export=ALL \
                    --job-name="dge-$model-$policy-$seed" "hpc/slurm/train_$model.sh"
            fi
        done
    done
done
