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
