#!/usr/bin/env bash
# Run on the Mac. Upload source and replay references only.
set -euo pipefail
cd "$(dirname "$0")/.."
COPYFILE_DISABLE=1 tar -czf - scripts/*.py reports/swap/{uci,review}-replay.csv |
ssh delgadoj2020@athene-login.hpc.fau.edu 'set -eu
root="$HOME/dyngrapheval-data"
base=$(mktemp -d "$root/swap-full-XXXXXXXX")
echo "Results in $base"
cd "$base"
tar -xzf -
export SWAP_PILOT="$root/swap-check-8X4J5kpa/reports/swap"
df -h "$root"
for dataset in uci review; do
    repo="$HOME/projects/DynGraphEval"
    if [ "$dataset" = uci ]; then repo="$repo-uci"; fi
    test -x "$repo/.venv/bin/python"
    test -f "$repo/models/tgat/model.py"
    test -s "$SWAP_PILOT/$dataset-pilot.npz"
done
for mode in check submit; do
    for dataset in uci review; do
        repo="$HOME/projects/DynGraphEval"
        mem=64G
        duration=3-00:00:00
        array=0-3%2
        if [ "$dataset" = uci ]; then
            repo="$repo-uci"
            mem=32G
            duration=06:00:00
            array=0
        fi
        export PYTHONPATH="$base:$repo" SWAP_GPU=1 TGAT_SCORING=joint OPENBLAS_NUM_THREADS=1
        set -- --partition=longq7-mri --gres=gpu:v100:1 --cpus-per-task=4 --mem="$mem" \
            --time="$duration" --array="$array" --job-name="full-$dataset" \
            --output="$base/%x-%A-%a-%j.log" \
            --wrap="$repo/.venv/bin/python -u -m scripts.swap_full $dataset"
        if [ "$mode" = check ]; then
            sbatch --test-only "$@"
        else
            job=$(sbatch --parsable "$@")
            echo "$dataset $job array=$array" | tee -a jobs.txt
        fi
    done
done'
