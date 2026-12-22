#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d /tmp/dge-comment-check.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
export DATA_DIR="$tmp/data" DATASET=tgbl-comment SEED=0 EPOCHS=1 PATIENCE=1
export TGAT_DEVICE=cpu TGAT_VALIDATION_DEVICE=cpu TGAT_RECENT_INDEX=1
export TGAT_SCORING=joint TGAT_NEGATIVE_POLICY=nonhistorical TGAT_STUDY_CONDITION=A
export TGAT_VALIDATION=stratified5 OMP_NUM_THREADS=1
export MAX_TRAIN_EVENTS=1000 MAX_VAL_EVENTS=50 MAX_TEST_EVENTS=50
export DYNGRAPHEVAL_MAX_TRAIN_EVENTS=1000 DYNGRAPHEVAL_MAX_VAL_EVENTS=50
export MLFLOW_TRACKING_URI="sqlite:///$tmp/mlflow.db" MLFLOW_EXPERIMENT_NAME=comment-check
source hpc/slurm/_common.sh
trap 'rm -rf "$tmp"' EXIT
JOB_ID=comment-cpu-check
JOB_REPO_DIR="$tmp/trainer"
cp -R src/TGB_TPNet "$JOB_REPO_DIR"
.venv/bin/python - "$JOB_REPO_DIR" "$DATASETS_DIR" <<'PY'
import sys, pickle, itertools
from pathlib import Path
import numpy as np
from tgb.linkproppred.dataset import LinkPropPredDataset
from src.TGB_TPNet.utils.tgb_paths import tgb_root
cache = Path(sys.argv[2])/"tgbl_comment"
cache.mkdir()
with open("data/phase3/comment.csv") as src, (cache/"tgbl-comment_edgelist.csv").open("w") as out:
    out.writelines(itertools.islice(src, 3001))
ds = LinkPropPredDataset(name="tgbl-comment", root=tgb_root(sys.argv[2]))
d = ds.full_data
u,v,t = [d[k] for k in ("sources","destinations","timestamps")]
nodes = len(set(u)|set(v))
for split, mask in [("val",ds.val_mask),("test",ds.test_mask)]:
    pairs = {(s,a,b):np.arange(a+1,a+21)%nodes for s,a,b in zip(u[mask],v[mask],t[mask])}
    with (cache/f"tgbl-comment_{split}_ns.pkl").open("wb") as f:
        pickle.dump(pairs,f)
p = Path(sys.argv[1])/"utils/DataLoader.py"
p.write_text(p.read_text().replace('"tgbl-comment": 994790', f'"tgbl-comment": {nodes}').replace('"tgbl-comment": 44314507', '"tgbl-comment": 3000'))
PY
hpc_train tgat
hpc_eval tgat
"$PYTHON" -c 'import json,sys;m=json.load(open(sys.argv[1])); assert m["dataset"]=="tgbl-comment" and m["per_event_artifact"]["n_records"]==2*m["n_test"];print("Comment CPU check passed")' "$RUN_METRICS"
