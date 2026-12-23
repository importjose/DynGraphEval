#!/usr/bin/env bash
# From the Mac. Stage code and small reference tables in a fresh cluster directory.
set -euo pipefail
cd "$(dirname "$0")/.."
COPYFILE_DISABLE=1 tar -czf - scripts/*.py reports/swap/{uci,review}-replay.csv |
ssh delgadoj2020@athene-login.hpc.fau.edu 'set -eu
base=$(mktemp -d "$HOME/dyngrapheval-data/swap-check-XXXXXXXX")
echo "Results in $base"
cd "$base"
tar -xzf -
for dataset in uci review; do
    repo="$HOME/projects/DynGraphEval"
    if [ "$dataset" = uci ]; then repo="$repo-uci"; fi
    test -x "$repo/.venv/bin/python"
    test -f "$repo/models/tgat/model.py"
done
for dataset in uci review; do
    repo="$HOME/projects/DynGraphEval"
    mem=64G
    if [ "$dataset" = uci ]; then repo="$repo-uci"; mem=32G; fi
    export PYTHONPATH="$base:$repo" SWAP_GPU=1 TGAT_SCORING=joint OPENBLAS_NUM_THREADS=1
    sbatch --partition=longq7-mri --gres=gpu:v100:1 --cpus-per-task=4 --mem="$mem"         --time=00:45:00 --job-name="swap-$dataset" --output="$base/%x-%j.log"         --wrap="$repo/.venv/bin/python -u -m scripts.swap_replay $dataset"
done'
