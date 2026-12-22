#!/usr/bin/env bash
# hpc/slurm/_common.sh — sourced by every model SLURM script
#
# Storage layout
# ──────────────
# DATA_DIR defaults to $HOME/dyngrapheval-data. Override at submission:
#
#   DATA_DIR=/work/$USER/dyngrapheval sbatch hpc/slurm/train_tgn.sh
#
# On Athene use /work or /scratchnvme to avoid home quota (~5GB datasets,
# ~500MB per checkpoint).
#
# Directory layout under DATA_DIR:
#   datasets/                        TGB downloads, shared across all jobs
#   checkpoints/{model}/{dataset}/   run{seed}.pkl per trained model
#   results/                         eval JSON outputs

# ── Paths ────────────────────────────────────────────────────────────────────
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="$REPO_DIR/.venv/bin/python"

# Guard: fail clearly if setup hasn't been run
if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: .venv not found at $REPO_DIR/.venv"
    echo "       Run 'bash hpc/setup.sh' on the login node first."
    exit 1
fi

DATA_DIR="${DATA_DIR:-$HOME/dyngrapheval-data}"
DATASETS_DIR="$DATA_DIR/datasets"
CHECKPOINTS_DIR="$DATA_DIR/checkpoints"
RESULTS_DIR="$DATA_DIR/results"
NEG_CACHE_DIR="$DATA_DIR/neg_cache"
OUTPUTS_DIR="$REPO_DIR/outputs"

mkdir -p "$DATASETS_DIR" "$CHECKPOINTS_DIR" "$RESULTS_DIR" "$NEG_CACHE_DIR" "$OUTPUTS_DIR"

# Per-run defaults (override via env vars at submission time)
DATASET="${DATASET:-tgbl-wiki}"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-50}"
PATIENCE="${PATIENCE:-5}"

# Safe job ID — $SLURM_JOB_ID is undefined when running outside SLURM
JOB_ID="${SLURM_JOB_ID:-local}"
RUN_MANIFEST=""

_mark_attempt_failed() {
    local exit_code=$?
    if [[ $exit_code -ne 0 && -n "${RUN_MANIFEST:-}" && -f "$RUN_MANIFEST" ]]; then
        "$PYTHON" "$REPO_DIR/scripts/provenance.py" fail \
            --manifest "$RUN_MANIFEST" --exit-code "$exit_code" || true
    fi
}
trap _mark_attempt_failed EXIT

# ── Per-job working copy of src/TGB_TPNet ─────────────────────────────────────
# _apply_patches() writes model-specific files into the repo working dir.
# Multiple concurrent jobs would race over the shared src/TGB_TPNet/ if they
# all used it directly. Each job gets its own copy under /tmp so patches never
# collide. /tmp is node-local storage (fast, not shared).
JOB_REPO_DIR="/tmp/TGB_TPNet_${JOB_ID}"

_setup_job_repo() {
    if [[ -d "$JOB_REPO_DIR" ]]; then
        echo "[common] Re-using existing job repo: $JOB_REPO_DIR"
    else
        echo "[common] Copying src/TGB_TPNet → $JOB_REPO_DIR"
        cp -r "$REPO_DIR/src/TGB_TPNet" "$JOB_REPO_DIR"
    fi
}

_cleanup_job_repo() {
    if [[ -d "$JOB_REPO_DIR" ]]; then
        echo "[common] Cleaning up job repo: $JOB_REPO_DIR"
        rm -rf "$JOB_REPO_DIR"
    fi
}

# ── helpers ───────────────────────────────────────────────────────────────────
hpc_train() {
    local MODEL="$1"; shift          # e.g. "tgn"

    # ── Named log file ────────────────────────────────────────────────────────
    # #SBATCH --output writes to outputs/%x_%j.out (model name + job ID).
    # Tee to a second file with full context in the name.
    local TIMESTAMP
    TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
    RUN_DIR="$DATA_DIR/runs/$DATASET/$MODEL/seed${SEED}/${JOB_ID}"
    RUN_CHECKPOINT="$RUN_DIR/checkpoint.pkl"
    RUN_METRICS="$RUN_DIR/metrics.json"
    RUN_MANIFEST="$RUN_DIR/manifest.json"
    mkdir -p "$RUN_DIR"
    if [[ -n "${TGAT_NEGATIVE_POLICY:-}" ]]; then
        case "$MODEL:$TGAT_NEGATIVE_POLICY" in
            tgat:historical|tgat:nonhistorical|tgat_no_enc:historical|tgat_no_enc:nonhistorical) ;;
            *) echo "Unsupported TGAT intervention" >&2; return 2 ;;
        esac
        export TGAT_SCHEDULE_PATH="$RUN_DIR/sampling.json"
    fi
    local LOG_FILE="$RUN_DIR/run.log"
    if [[ "$JOB_ID" == local-* ]]; then
        touch "$LOG_FILE"
        echo "[local] $LOG_FILE"
        exec >>"$LOG_FILE" 2>&1
    elif [[ ${DGE_REVIEW_HPC:-} == 1 ]]; then
        echo "Detailed logs: $LOG_FILE and $RUN_DIR/error.log"
        exec >>"$LOG_FILE" 2>>"$RUN_DIR/error.log"
    else
        exec > >(tee -a "$LOG_FILE") 2>&1
    fi
    echo "[log] $LOG_FILE"

    "$PYTHON" "$REPO_DIR/scripts/provenance.py" init \
        --manifest "$RUN_MANIFEST" --dataset "$DATASET" --variant "$MODEL" \
        --seed "$SEED" --run-id "$JOB_ID"

    _setup_job_repo
    # Every attempt gets private trainer state. Baseline wrappers otherwise
    # point saved_models at a shared directory and can load another seed/model.
    mkdir -p "$RUN_DIR/trainer"
    rm -rf "$JOB_REPO_DIR/saved_models"
    ln -s "$RUN_DIR/trainer" "$JOB_REPO_DIR/saved_models"

    echo "========================================================"
    echo "[train] Job $JOB_ID on $(hostname)"
    echo "[train] model=$MODEL  dataset=$DATASET  seed=$SEED  epochs=$EPOCHS"
    echo "[train] DATA_DIR=$DATA_DIR"
    echo "[train] repo_dir=$JOB_REPO_DIR"
    echo "========================================================"

    "$PYTHON" "$REPO_DIR/models/$MODEL/train.py" \
        --dataset         "$DATASET" \
        --seed            "$SEED" \
        --epochs          "$EPOCHS" \
        --patience        "$PATIENCE" \
        --repo_dir        "$JOB_REPO_DIR" \
        --datasets_cache  "$DATASETS_DIR" \
        --checkpoints_dir "$RUN_DIR/checkpoints" \
        "$@"

    local TRAINER_CHECKPOINT="$RUN_DIR/checkpoints/$DATASET/run${SEED}.pkl"
    if [[ ! -f "$TRAINER_CHECKPOINT" ]]; then
        echo "ERROR: expected checkpoint not found: $TRAINER_CHECKPOINT" >&2
        return 1
    fi
    cp "$TRAINER_CHECKPOINT" "$RUN_CHECKPOINT"
    "$PYTHON" "$REPO_DIR/scripts/provenance.py" finalize \
        --manifest "$RUN_MANIFEST" --checkpoint "$RUN_CHECKPOINT" \
        --actual-seed "$SEED"
    # Preserve an immutable training-only receipt before evaluation appends its
    # own dataset/protocol/artifact metadata to manifest.json.
    cp "$RUN_MANIFEST" "$RUN_DIR/training_manifest.json"
}

hpc_eval() {
    local MODEL="$1"

    echo "========================================================"
    echo "[eval]  Job $JOB_ID | model=$MODEL  dataset=$DATASET  seed=$SEED"
    echo "========================================================"

    : "${RUN_CHECKPOINT:?hpc_train must run before hpc_eval}"
    local EVAL_EXTRA_ARGS=()
    if [[ ( "$JOB_ID" == local-full-*-* || "$JOB_ID" == local-mps-*-* || "$JOB_ID" == local-hybrid-*-* ) && -n "${TGAT_TEST_CACHE:-}" ]]; then
        EVAL_EXTRA_ARGS+=(--score-cache "$TGAT_TEST_CACHE")
    fi
    if [[ $DATASET == tgbl-uci && ${mode:-} == uci-full ]]; then
        EVAL_EXTRA_ARGS+=(--score-cache "$RUN_DIR/scores.sqlite")
    fi
    if [[ -n "${MAX_TEST_EVENTS:-}" ]]; then
        EVAL_EXTRA_ARGS+=(--max_test_events "$MAX_TEST_EVENTS")
    fi
    if [[ -n "${MAX_TRAIN_EVENTS:-}" ]]; then
        EVAL_EXTRA_ARGS+=(--max_train_events "$MAX_TRAIN_EVENTS")
    fi
    if [[ -n "${MAX_VAL_EVENTS:-}" ]]; then
        EVAL_EXTRA_ARGS+=(--max_val_events "$MAX_VAL_EVENTS")
    fi
    "$PYTHON" "$REPO_DIR/hpc/eval.py" \
        --model            "$MODEL" \
        --checkpoint       "$RUN_CHECKPOINT" \
        --output           "$RUN_METRICS" \
        --dataset          "$DATASET" \
        --seed             "$SEED" \
        --datasets_dir     "$DATASETS_DIR" \
        --results_dir      "$RESULTS_DIR" \
        --neg_cache_dir    "$NEG_CACHE_DIR" \
        ${EVAL_EXTRA_ARGS[@]+"${EVAL_EXTRA_ARGS[@]}"}

    _cleanup_job_repo
}
