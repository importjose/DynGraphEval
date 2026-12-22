#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${DATA_DIR:?Set HPC_DATA_DIR to a shared absolute path}"
[[ $DATA_DIR == /* ]] || exit 2
cells=("$@")
if (( ! $# )); then cells=(A0 B0 C0 D0 A1 B1 C1 D1 A2 B2 C2 D2); fi
seen=" "
for cell in "${cells[@]}"; do
    if [[ ! $cell =~ ^[ABCD][012]$ || $seen == *" $cell "* ]]; then
        echo "Expected distinct cells A0 through D2, got $cell" >&2
        exit 2
    fi
    seen+="$cell "
done
partition=${REVIEW_PARTITION:-longq7-eng}
gpu=${REVIEW_GPU:-a100}
account=${REVIEW_ACCOUNT:-}
revision=$(git rev-parse HEAD)
info=$(scontrol -o show partition "$partition")
groups=$(id -Gn)
echo "$info"
echo "Groups: $groups, Slurm account: ${account:-default}"
allowed=$(awk '{for(i=1;i<=NF;i++) if($i~/^AllowGroups=/) print substr($i,13)}' <<< "$info")
if [[ -n $allowed && $allowed != ALL ]]; then
    match=0
    for group in $groups; do
        if [[ ,$allowed, == *,"$group",* ]]; then match=1; fi
    done
    if [[ $match == 0 ]]; then echo "Group access denied for $partition" >&2; exit 1; fi
fi
resources=$(sinfo -h -p "$partition" -o %G)
if ! grep -iqE "gpu:$gpu:[1-9]" <<< "$resources"; then
    echo "No $gpu GPU advertised on $partition: $resources" >&2
    exit 1
fi
mkdir -p "$DATA_DIR"/{submissions,review-exports,runs}
batch=$(mktemp -d "$DATA_DIR/submissions/review-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
echo "Submission directory: $batch"
exec > >(tee -a "$batch/submit.log") 2>&1
# Keep unrelated submission defaults from holding or serializing the grid.
unset SBATCH_DEPENDENCY SBATCH_HOLD SBATCH_WAIT SBATCH_ARRAY_INX
args=(--partition="$partition" --gres="gpu:$gpu:1" --nodes=1 --ntasks=1
      --cpus-per-task=4 --mem=64G --time="${REVIEW_TIME:-24:00:00}"
      --output="$batch/%x-%j.out" --error="$batch/%x-%j.err" --no-requeue)
if [[ $partition == longq7-eng ]]; then args+=(--exclude=nodegpu039); fi
if [[ -n $account ]]; then args+=(--account="$account"); fi
script=hpc/slurm/review_job.sh
echo "Revision $revision, options ${args[*]}"
sbatch --test-only "${args[@]}" --job-name=review-A0 "$script" A 0 "$DATA_DIR" "$gpu" "$revision"
if [[ ! -x .venv/bin/python ]]; then bash hpc/setup.sh; fi
.venv/bin/python -c 'import torch,mlflow,tgb,numba; assert torch.version.cuda, "Run bash hpc/setup.sh to install CUDA PyTorch"'
bash hpc/prefetch.sh tgbl-review
for file in edgelist_v2.csv val_ns_v2.pkl test_ns_v2.pkl; do
    path="$DATA_DIR/datasets/tgbl_review/tgbl-review_$file"
    [[ -s $path ]] || { echo "Missing $path" >&2; exit 1; }
done
.venv/bin/python scripts/run_space.py "$DATA_DIR" review "${#cells[@]}"
printf 'condition\tseed\tjob_id\tstdout\tstderr\trun_dir\n' > "$batch/jobs.tsv"
for cell in "${cells[@]}"; do
    condition=${cell:0:1}
    seed=${cell:1}
    name=review-$condition$seed
    echo "Submitting $name"
    response=$(sbatch --parsable "${args[@]}" --job-name="$name" \
        "$script" "$condition" "$seed" "$DATA_DIR" "$gpu" "$revision") || {
        echo "Stopped at $name. Check $batch/jobs.tsv before resubmitting." >&2; exit 1;
    }
    job=${response%%;*}
    [[ $job =~ ^[0-9]+$ ]] || { echo "Unexpected Slurm response: $response" >&2; exit 1; }
    model=tgat
    case $condition in B|D) model=tgat_no_enc ;; esac
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$condition" "$seed" "$job" "$batch/$name-$job.out" \
        "$batch/$name-$job.err" "$DATA_DIR/runs/tgbl-review/$model/seed$seed/$job" | tee -a "$batch/jobs.tsv"
done
echo "Slurm accepted ${#cells[@]} independent jobs. Receipt: $batch/jobs.tsv"
