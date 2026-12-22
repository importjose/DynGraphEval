.DEFAULT_GOAL := help
PYTHON := .venv/bin/python
LOCAL_DATA ?= $(CURDIR)/data
DEVICE ?= cpu
# Local iterations use a fixed subset. The study retains full validation by default.
LOCAL_VALIDATION ?= stratified5
MLFLOW_SERVER ?= http://localhost:5050
STUDY_VALIDATION ?= full

.PHONY: help setup test data check doctor local-smoke hpc-study-plan hpc-study-full
help:
	@printf '%s\n' \
	  'make setup        Sync Python 3.11 and training packages with uv' \
	  'make progress     Watch the latest full local job on one line (Ctrl+C exits viewer)' \
	  'make status       Print one progress snapshot' \
	  'make doctor       Show Python, torch, CUDA, MPS and dataset paths' \
	  'make test         Run the local regression suite' \
	  'make data         Fetch tgbl-wiki if missing and check both full masks' \
	  'make check        Run tests and data checks without training' \
	  'make mlflow-check Check the tracking API without starting a job' \
	  'make local-mlflow CONDITION=B SEED=0   Train and evaluate (DEVICE=cpu, mps or hybrid)' \
	  'make local-full   Run A with 5% validation (DEVICE=cpu, mps or hybrid) (LOCAL_VALIDATION=full for all)' \
	  'make local-resume RUN=local-full-A-...   Recover a saved CPU job in a new directory' \
	  'make test-quick   Exploratory 5% evaluation of the latest trained A checkpoint' \
	  'make test-full    Score the full test set, reusing saved scores' \
	  'make test-resume  Continue full scoring from saved scores' \
	  'make review-hpc    Submit 12 independent Reviews jobs from Athene' \
	  'make review-mlflow-live  Watch Athene metrics from this Mac via SSH' \
	  'make review-mlflow Import completed Reviews runs from the Mac' \
	  'make review-preflight  Check ID mapping, official negatives and day bands' \
	  'make review-smoke CONDITION=A DEVICE=hybrid  Run one bounded Reviews job' \
	  'make review-audit Download and audit Amazon Reviews without training' \
	  'make wiki-robustness  Run all Wiki robustness checks from saved CPU scores' \
	  'make wiki-robustness-smoke  Exercise each check on 100 edits' \
	  'make analysis     Rebuild the 12-run report, CSVs and figures' \
	  'make overnight    Test saved seed 2 models on CPU, two at a time' \
	  'make compare-training   Compare three CPU and MPS epochs with CPU test scoring' \
	  'make gpu-check    Verify TGAT ties on MPS without retraining' \
	  'make bench DEVICE=mps  Benchmark TGAT on cpu or mps (default cpu)' \
	  'make local-smoke  Train four short local runs (DEVICE=cpu, mps or hybrid)' \
	  'make hpc-study-plan       Print the 12-run matrix locally' \
	  'make hpc-push / hpc-setup / hpc-prefetch / hpc-test   Prepare Athene' \
	  'make hpc-tgat-study-smoke Submit four bounded GPU jobs' \
	  'make hpc-study-full SMOKE_IDS="A B C D"   Verify smoke job IDs and submit 12 jobs'

setup:
	uv sync --locked --python 3.11 --extra train

$(PYTHON):
	$(MAKE) setup

doctor: | $(PYTHON)
	@$(PYTHON) -c 'import sys, torch; print(sys.executable, sys.version); print("torch", torch.__version__, "CUDA", torch.cuda.is_available(), "MPS", torch.backends.mps.is_available())'
	@echo "Datasets: $(LOCAL_DATA)/datasets"

test: | $(PYTHON)
	$(PYTHON) -m unittest discover -s tests -v

data: | $(PYTHON)
	mkdir -p "$(LOCAL_DATA)/datasets"
	$(PYTHON) scripts/check_tgat_study.py --datasets-dir "$(LOCAL_DATA)/datasets"

check: test data

.PHONY: mlflow-check local-mlflow
mlflow-check: | $(PYTHON)
	@MLFLOW_TRACKING_URI="$(MLFLOW_SERVER)" $(PYTHON) scripts/study_tracking.py check

local-mlflow: mlflow-check
	@DATA_DIR="$(LOCAL_DATA)" TGAT_VALIDATION="$(LOCAL_VALIDATION)" MLFLOW_TRACKING_URI="$(MLFLOW_SERVER)" \
	  $(PYTHON) scripts/local_job.py local-mlflow --device "$(DEVICE)" --condition "$(CONDITION)" --seed "$(SEED)"

.PHONY: local-full local-resume test-quick test-full test-resume
local-full local-resume test-quick test-full test-resume: | $(PYTHON)
	@DATA_DIR="$(LOCAL_DATA)" TGAT_VALIDATION="$(LOCAL_VALIDATION)" $(PYTHON) scripts/local_job.py $@ --device "$(DEVICE)" --run "$(RUN)"

.PHONY: bench gpu-check
gpu-check: | $(PYTHON)
	@TGAT_SCORING=joint TGAT_DEVICE=mps $(PYTHON) -m scripts.check_tgat_ties --data "$(LOCAL_DATA)"

bench: | $(PYTHON)
	@DATA_DIR="$(abspath $(LOCAL_DATA))" bash scripts/local_benchmark.sh "$(DEVICE)"

local-smoke: check
	DATA_DIR="$(LOCAL_DATA)" TGAT_DEVICE="$(DEVICE)" bash scripts/local_tgat_smoke.sh

hpc-study-plan:
	@TGAT_VALIDATION="$(STUDY_VALIDATION)" bash hpc/slurm/submit_tgat_study.sh --plan

hpc-study-full:
	@case "$(STUDY_VALIDATION)" in full|stratified5) ;; *) echo "Use full or stratified5"; exit 2 ;; esac
	@printf '%s\n' "$(SMOKE_IDS)" | grep -Eq '^[0-9]+ [0-9]+ [0-9]+ [0-9]+$$' || { echo "Provide four numeric SMOKE_IDS in A B C D order"; exit 2; }
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) 'cd $(HPC_DIR) && DATA_DIR=$(HPC_DATA_DIR) TGAT_VALIDATION=$(STUDY_VALIDATION) bash hpc/slurm/submit_tgat_study.sh --submit $(SMOKE_IDS)'

MLFLOW_DB := sqlite:///$(CURDIR)/mlflow.db

mlflow:
	MLFLOW_TRACKING_URI=$(MLFLOW_DB) mlflow ui

# ── HPC (FAU Athene) ──────────────────────────────────────────────────────────
# Override HPC_HOST/HPC_DIR/HPC_DATA_DIR if your Athene account uses other paths.
#
# DATA_DIR controls where datasets, checkpoints, and results are stored
# on the HPC. The time-scale experiments use DATA_DIR/runs/<dataset>/<variant>/seed<N>/<job-id>/.
# Override if your home quota is small:
#   make hpc-train MODEL=tgn HPC_DATA_DIR=/work/$$USER/dyngrapheval
#
# Storage layout on HPC (under DATA_DIR):
#   datasets/                  TGB downloads, shared across models (~5GB)
#   checkpoints/{model}/{ds}/  run{seed}.pkl per trained model
#   results/                   eval JSON outputs
HPC_HOST     ?= delgadoj2020@athene-login.hpc.fau.edu
HPC_DIR      ?= /mnt/beegfs/home/delgadoj2020/projects/DynGraphEval
HPC_DATA_DIR ?= /mnt/beegfs/home/delgadoj2020/dyngrapheval-data
HPC_SSH_OPTS ?= -o IdentitiesOnly=yes
SMOKE_MODELS   ?= tgn tgat graphmixer
SMOKE_SEEDS    ?= 0 1
SMOKE_ABLATIONS ?= tgn_fixed_enc tgn_constant_input tgn_no_enc \
                    tgat_fixed_enc tgat_constant_input tgat_no_enc \
                    graphmixer_constant_input graphmixer_no_enc

# Copy repo to HPC (excludes large/generated artifacts)
hpc-push:
	python3 scripts/provenance.py source --output .source-provenance.json
	rsync -avz -e "ssh $(HPC_SSH_OPTS)" --exclude='.venv' --exclude='__pycache__' \
	    --exclude='*.pyc' --exclude='.git' --exclude='mlruns' \
	    --exclude='data/' --exclude='results/' --exclude='outputs/' --exclude='runs/' \
	    --exclude='archive/' --exclude='docs/' --exclude='evidence/' \
	    --exclude='*.ipynb' --exclude='*.pdf' --exclude='.DS_Store' \
	    . $(HPC_HOST):$(HPC_DIR)/

# One-time environment setup on HPC login node
hpc-setup:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) "cd $(HPC_DIR) && bash hpc/setup.sh"

# Run the full CPU regression suite in the pinned Athene environment.
hpc-test:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) "cd $(HPC_DIR) && DYNGRAPHEVAL_DEPLOYMENT_TEST=1 .venv/bin/python -m unittest discover -s tests -v"

# Download datasets on login node before submitting jobs (compute nodes have no internet)
# Usage: make hpc-prefetch DATASETS="tgbl-wiki tgbl-review"
hpc-prefetch:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) "cd $(HPC_DIR) && DATA_DIR=$(HPC_DATA_DIR) bash hpc/prefetch.sh $(DATASETS)"

# Submit a train+eval job (MODEL required; each script trains then evaluates)
# Usage: make hpc-train MODEL=tgn
#        make hpc-train MODEL=tgn DATASET=tgbl-review SEED=1
hpc-train:
	@test -n "$(MODEL)" || (echo "ERROR: MODEL is required. Usage: make hpc-train MODEL=tgn"; exit 1)
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) "cd $(HPC_DIR) && \
	    DATA_DIR=$(HPC_DATA_DIR) \
	    $(if $(DATASET),DATASET=$(DATASET),) \
	    $(if $(SEED),SEED=$(SEED),) \
	    $(if $(GRANULARITY),GRANULARITY=$(GRANULARITY),) \
	    sbatch hpc/slurm/train_$(MODEL).sh"

# Run CPU and full-data checks before submitting the four TGAT smoke jobs.
.PHONY: hpc-tgat-study-smoke
hpc-tgat-study-smoke:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) 'cd $(HPC_DIR) && DATA_DIR=$(HPC_DATA_DIR) bash hpc/slurm/submit_tgat_study_smoke.sh'

# Submit one-epoch Phase 1 smoke jobs in one authenticated SSH session.
hpc-smoke:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) 'cd $(HPC_DIR) && \
	  for model in $(SMOKE_MODELS); do \
	    for seed in $(SMOKE_SEEDS); do \
	      DATA_DIR=$(HPC_DATA_DIR) sbatch --export=ALL,DATA_DIR=$(HPC_DATA_DIR),MODEL=$$model,SEED=$$seed \
	        hpc/slurm/smoke_phase1.sh; \
	    done; \
	  done; \
	  for model in $(SMOKE_ABLATIONS); do \
	    DATA_DIR=$(HPC_DATA_DIR) sbatch --export=ALL,DATA_DIR=$(HPC_DATA_DIR),MODEL=$$model,SEED=0 \
	      hpc/slurm/smoke_phase1.sh; \
	  done'

# Start the seven stateless seed-0 cells after smoke validation.
hpc-core-nontgn-pilot:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) 'cd $(HPC_DIR) && \
	  DATA_DIR=$(HPC_DATA_DIR) DATASET=$${DATASET:-tgbl-wiki} SEEDS=0 \
	  MODELS_OVERRIDE="tgat tgat_fixed_enc tgat_constant_input tgat_no_enc graphmixer graphmixer_constant_input graphmixer_no_enc" \
	  bash hpc/slurm/submit_core_matrix.sh'

# Run one full TGN seed-0 cell to measure the remaining runtime gate.
hpc-tgn-runtime-pilot:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) 'cd $(HPC_DIR) && \
	  DATA_DIR=$(HPC_DATA_DIR) DATASET=$${DATASET:-tgbl-wiki} SEEDS=0 \
	  MODELS_OVERRIDE="tgn" bash hpc/slurm/submit_core_matrix.sh'

# Submit the 3-architecture x 4-width elapsed-time bin matrix for seed 0.
hpc-bin-pilot:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) 'cd $(HPC_DIR) && \
	  DATA_DIR=$(HPC_DATA_DIR) DATASET=$${DATASET:-tgbl-wiki} SEEDS=0 \
	  bash hpc/slurm/submit_bin_matrix.sh'

# Submit seeds 1 and 2 after the seed-0 bin pilot validates.
hpc-bin-full:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) 'cd $(HPC_DIR) && \
	  DATA_DIR=$(HPC_DATA_DIR) DATASET=$${DATASET:-tgbl-wiki} SEEDS="1 2" \
	  bash hpc/slurm/submit_bin_matrix.sh'

# Submit the locked 11-cell seed-0 implementation pilot.
hpc-core-pilot:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) 'cd $(HPC_DIR) && \
	  DATA_DIR=$(HPC_DATA_DIR) DATASET=$${DATASET:-tgbl-wiki} SEEDS=0 \
	  bash hpc/slurm/submit_core_matrix.sh'

# Submit the locked 11-cell × 3-seed confirmatory matrix. Use only after pilot validation.
hpc-core-full:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) 'cd $(HPC_DIR) && \
	  DATA_DIR=$(HPC_DATA_DIR) DATASET=$${DATASET:-tgbl-wiki} SEEDS="0 1 2" \
	  bash hpc/slurm/submit_core_matrix.sh'

# Submit the CPU-only Phase 2 Recency/Explore retention and sampler audit.
hpc-recency-audit:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) 'cd $(HPC_DIR) && \
	  DATA_DIR=$(HPC_DATA_DIR) DATASET=$${DATASET:-tgbl-wiki} \
	  sbatch --export=ALL,DATA_DIR=$(HPC_DATA_DIR),DATASET=$${DATASET:-tgbl-wiki} \
	    hpc/slurm/analyze_recency_inactivity.sh'

# Check status of your HPC jobs
hpc-status:
	ssh $(HPC_SSH_OPTS) $(HPC_HOST) "squeue -u \$$USER"

# Download only small run metadata and metrics; never pull huge checkpoints by default.
# Remote generated JSON remains in results/. Curated local evidence lives under
# evidence/results/ and is governed by its validity registry.
hpc-fetch:
	mkdir -p runs results
	rsync -avz -e "ssh $(HPC_SSH_OPTS)" --prune-empty-dirs --include='*/' --include='metrics.json' \
	    --include='manifest.json' --include='training_manifest.json' --include='validation.json' \
	    --include='*.per_event.jsonl' --exclude='*' \
	    $(HPC_HOST):$(HPC_DATA_DIR)/runs/ runs/
	rsync -avz -e "ssh $(HPC_SSH_OPTS)" $(HPC_HOST):$(HPC_DATA_DIR)/results/ results/

hpc-fetch-bin-occupancy:
	mkdir -p bin_occupancy
	rsync -avz -e "ssh $(HPC_SSH_OPTS)" $(HPC_HOST):$(HPC_DATA_DIR)/bin_occupancy/ bin_occupancy/

hpc-fetch-recency-audit:
	mkdir -p evidence/recency_explore_audit
	rsync -avz -e "ssh $(HPC_SSH_OPTS)" \
	  $(HPC_HOST):$(HPC_DATA_DIR)/recency_explore_audit/ evidence/recency_explore_audit/

hpc-fetch-logs:
	mkdir -p runs
	rsync -avz -e "ssh $(HPC_SSH_OPTS)" --prune-empty-dirs --include='*/' --include='run.log' \
	    --exclude='*' $(HPC_HOST):$(HPC_DATA_DIR)/runs/ runs/

# Fetch a single run's checkpoint when needed (DATASET, MODEL, SEED, RUN_ID required).
hpc-fetch-checkpoint:
	@test -n "$(DATASET)" -a -n "$(MODEL)" -a -n "$(SEED)" -a -n "$(RUN_ID)" || \
	    (echo 'Usage: make hpc-fetch-checkpoint DATASET=tgbl-wiki MODEL=tgn_time_day SEED=0 RUN_ID=<job-id>'; exit 1)
	mkdir -p runs/$(DATASET)/$(MODEL)/seed$(SEED)/$(RUN_ID)
	rsync -avz -e "ssh $(HPC_SSH_OPTS)" $(HPC_HOST):$(HPC_DATA_DIR)/runs/$(DATASET)/$(MODEL)/seed$(SEED)/$(RUN_ID)/checkpoint.pkl \
	    runs/$(DATASET)/$(MODEL)/seed$(SEED)/$(RUN_ID)/checkpoint.pkl

.PHONY: progress status
progress status:
	@$(PYTHON) scripts/progress.py --runs "$(LOCAL_DATA)/runs" $(if $(LOG),--log "$(LOG)") $(if $(filter status,$@),--once)

# Retry only the reporting step of an existing tracked job.
.PHONY: sync-results
sync-results: mlflow-check
	@set -e; set -- "$(LOCAL_DATA)"/runs/tgbl-wiki/*/seed"$(SEED)"/local-full-"$(CONDITION)"-*; \
	  if [ "$$#" != 1 ] || [ ! -f "$$1/mlflow_run_id" ]; then echo "Expected one tracked run for CONDITION and SEED"; exit 1; fi; \
	  MLFLOW_TRACKING_URI="$(MLFLOW_SERVER)" $(PYTHON) scripts/study_tracking.py results "$$1" "$(LOCAL_DATA)/datasets"

.PHONY: compare-training
compare-training: | $(PYTHON)
	@DATA_DIR="$(abspath $(LOCAL_DATA))" bash scripts/compare_training.sh

.PHONY: overnight overnight-plan
overnight: | $(PYTHON)
	@caffeinate -i $(PYTHON) scripts/overnight.py --data "$(LOCAL_DATA)"

overnight-plan: | $(PYTHON)
	@$(PYTHON) scripts/overnight.py --data "$(LOCAL_DATA)" --plan

ANALYSIS_OUT ?= reports/tgat-wiki
.PHONY: analysis
analysis: | $(PYTHON)
	@mkdir -p "$(ANALYSIS_OUT)"
	@MPLCONFIGDIR="$(abspath $(LOCAL_DATA))/mpl-cache" MPLBACKEND=Agg $(PYTHON) -m scripts.study_analysis --data "$(LOCAL_DATA)" --out "$(ANALYSIS_OUT)"

.PHONY: review-audit
review-audit: | $(PYTHON)
	@$(PYTHON) -u -m scripts.review_audit --datasets-dir "$(LOCAL_DATA)/datasets" --out reports/tgbl-review

.PHONY: review-preflight
review-preflight: | $(PYTHON)
	@$(PYTHON) -u -m scripts.review_preflight --datasets-dir "$(LOCAL_DATA)/datasets" --out reports/tgbl-review

.PHONY: review-smoke
review-smoke: | $(PYTHON)
	@DATA_DIR="$(abspath $(LOCAL_DATA))" bash scripts/review_smoke.sh "$(or $(CONDITION),A)" "$(DEVICE)"

# Run on the Athene login node, from a checkout on shared storage.
.PHONY: review-hpc review-mlflow
review-hpc:
	@DATA_DIR="$(HPC_DATA_DIR)" bash hpc/slurm/submit_review.sh

# Run on the machine that can reach both Athene and the MLflow server.
review-mlflow: mlflow-check
	@mkdir -p "$(LOCAL_DATA)/review-exports"
	rsync -az -e "ssh $(HPC_SSH_OPTS)" "$(HPC_HOST):$(HPC_DATA_DIR)/review-exports/" "$(LOCAL_DATA)/review-exports/"
	@MLFLOW_TRACKING_URI="$(MLFLOW_SERVER)" $(PYTHON) scripts/review_tracking.py sync "$(LOCAL_DATA)/review-exports"

.PHONY: review-mlflow-live
REVIEW_INTERVAL ?= 30
review-mlflow-live: mlflow-check
	@MLFLOW_TRACKING_URI="$(MLFLOW_SERVER)" $(PYTHON) scripts/review_live.py \
		"$(HPC_HOST)" "$(HPC_DATA_DIR)" --options="$(HPC_SSH_OPTS)" --interval "$(REVIEW_INTERVAL)"

.PHONY: review-profile review-neighbors
review-neighbors: | $(PYTHON)
	@$(PYTHON) scripts/benchmark_review_neighbors.py "$(LOCAL_DATA)"

review-profile:
	@mkdir -p "$(HPC_DATA_DIR)/benchmarks"
	@sbatch --partition=longq7-eng --gres=gpu:a100:1 --exclude=nodegpu039 \
		--cpus-per-task=4 --mem=64G --time=02:00:00 --job-name=review-profile \
		--output="$(HPC_DATA_DIR)/benchmarks/profile-%j.out" \
		--error="$(HPC_DATA_DIR)/benchmarks/profile-%j.err" \
		hpc/slurm/profile_review.sh "$(HPC_DATA_DIR)"

WIKI_ROBUSTNESS_OUT ?= reports/wiki-robustness
.PHONY: wiki-robustness wiki-robustness-smoke wiki-statistics wiki-candidates wiki-equal-size wiki-mixed wiki-robustness-report
wiki-robustness: WIKI_STAGE = all
wiki-robustness-smoke: WIKI_STAGE = smoke
wiki-statistics: WIKI_STAGE = statistics
wiki-candidates: WIKI_STAGE = candidates
wiki-equal-size: WIKI_STAGE = equal
wiki-mixed: WIKI_STAGE = mixed
wiki-robustness wiki-robustness-smoke wiki-statistics wiki-candidates wiki-equal-size wiki-mixed: | $(PYTHON)
	@OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) -u -m scripts.wiki_robustness $(WIKI_STAGE) --data "$(LOCAL_DATA)" --out "$(WIKI_ROBUSTNESS_OUT)"
wiki-robustness-report: | $(PYTHON)
	@$(PYTHON) -m scripts.wiki_robustness_report "$(WIKI_ROBUSTNESS_OUT)/full"

.PHONY: wiki-preference
wiki-preference: | $(PYTHON)
	@$(PYTHON) -m scripts.wiki_preference --data "$(LOCAL_DATA)" --out "$(WIKI_ROBUSTNESS_OUT)/full"

.PHONY: wiki-matched-ac
wiki-matched-ac: | $(PYTHON)
	@$(PYTHON) -m scripts.wiki_matched_ac --data "$(LOCAL_DATA)" --out "$(WIKI_ROBUSTNESS_OUT)/full"
