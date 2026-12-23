#!/usr/bin/env bash
# One-time migration of the December 21 Reviews grid. Run from the original checkout.
set -euo pipefail
data=${DATA_DIR:-$HOME/dyngrapheval-data}
old="$data/submissions/review-20261221T163046Z-8BOHRTZO/jobs.tsv"
revision=b78cebf50711eddd674541f2a5a05cb9412f8e05
script=hpc/slurm/review_job.sh
[[ $(git rev-parse HEAD) == "$revision" && -f $old && -f $script ]] || {
    echo "Check the original checkout and jobs.tsv" >&2; exit 1; }
git diff --quiet HEAD -- hpc models src scripts evaluate || { echo 'Local source changes detected' >&2; exit 1; }
id -Gn | tr ' ' '\n' | grep -x gpu-mri >/dev/null
batch=$(mktemp -d "$data/submissions/mri-review-XXXXXXXX")
echo "Receipts and logs: $batch"
unset SBATCH_DEPENDENCY SBATCH_WAIT SBATCH_ARRAY_INX SBATCH_HOLD
args=(--partition=longq7-mri --gres=gpu:v100:1 --nodes=1 --ntasks=1 --cpus-per-task=4
      --mem=64G --time=24:00:00 --output="$batch/%x-%j.out" --error="$batch/%x-%j.err" --no-requeue)
sbatch --test-only "${args[@]}" --job-name=review-C0 "$script" C 0 "$data" v100 "$revision"
printf 'condition\tseed\tjob_id\tstdout\tstderr\trun_dir\toriginal_id\n' > "$batch/jobs.tsv"
state() { squeue -h -u "$USER" -o '%i %j %P %T %r' | awk -v j="$1" '$1==j'; }
while IFS=$'\t' read -r cond seed id rest; do
    [[ $id =~ ^50156(2[5-9]|3[0-4])$ ]] || continue
    [[ $cond =~ ^[ABCD]$ && $seed =~ ^[012]$ ]] || exit 1
    name="review-$cond$seed"
    prefix="$id $name longq7-eng PENDING"
    case "$(state "$id")" in
        "$prefix Priority"|"$prefix Resources") ;;
        *) echo "Skipping $id ($name), no longer waiting for priority or resources"; continue ;;
    esac
    result=$(sbatch --parsable --hold "${args[@]}" --job-name="$name" "$script" "$cond" "$seed" "$data" v100 "$revision")
    new=${result%%;*}
    [[ $new =~ ^[0-9]+$ ]] || exit 1
    echo "$id -> $new ($name) held"
    model=tgat
    case $cond in B|D) model=tgat_no_enc ;; esac
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$cond" "$seed" "$new" "$batch/$name-$new.out" "$batch/$name-$new.err" \
        "$data/runs/tgbl-review/$model/seed$seed/$new" "$id" >> "$batch/jobs.tsv"
    if ! scontrol hold "$id" || [[ $(state "$id") != "$prefix "* ]]; then
        scancel "$new"
        echo "Skipped $id after state change"
        continue
    fi
    scancel --state=PENDING "$id"
    original=$(state "$id")
    for delay in 1 2 3; do
        [[ $original == "$prefix "* ]] || break
        sleep "$delay"
        original=$(state "$id")
    done
    if [[ -n $original && $original != "$id $name longq7-eng CANCELLED "* && $original != "$id $name longq7-eng COMPLETING "* ]]; then
        echo "Check $id before releasing held replacement $new" >&2
        exit 1
    fi
    scontrol release "$new"
    echo "Released $name on MRI as $new"
done < "$old"
squeue -u "$USER" -o '%.10i %.15j %.15P %.10T %R'
