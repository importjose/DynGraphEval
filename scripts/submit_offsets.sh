#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m scripts.offset_refs
COPYFILE_DISABLE=1 tar -czf - scripts/*.py reports/swap/{uci,review}-offset.csv |
ssh delgadoj2020@athene-login.hpc.fau.edu 'set -eu
base=$(mktemp -d "$HOME/dyngrapheval-data/offset-XXXXXXXX")
echo "Results in $base"
cd "$base"
tar -xzf -
for name in uci review; do
    cp reports/swap/$name-offset.csv reports/swap/$name-replay.csv
done
for mode in check submit; do
    for name in uci review; do
        repo="$HOME/projects/DynGraphEval"
        if [ "$name" = uci ]; then repo="$repo-uci"; fi
        export PYTHONPATH="$base:$repo" SWAP_GPU=1 TGAT_SCORING=joint OPENBLAS_NUM_THREADS=1
        set -- --partition=longq7-mri --gres=gpu:v100:1 --cpus-per-task=4 --mem=64G \
            --time=06:00:00 --job-name="offset-$name" --output="$base/%x-%j.log" \
            --wrap="$repo/.venv/bin/python -u -m scripts.offset_gpu $name"
        if [ "$mode" = check ]; then
            sbatch --test-only "$@"
        else
            job=$(sbatch --parsable "$@")
            echo "$name $job" | tee -a jobs.txt
        fi
    done
done'
