#!/usr/bin/env bash
# Transfer only compressed per-message ranks from the verified December batch.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/uci
tmp=$(mktemp reports/uci/ranks.XXXXXXXX)
trap 'rm -f "$tmp"' EXIT
ssh delgadoj2020@athene-login.hpc.fau.edu 'cd ~/projects/DynGraphEval-uci && .venv/bin/python -B -' >"$tmp" <<'PY'
import csv,json,sys,gzip
from pathlib import Path
from scripts.submit_comment import verify
receipt=Path.home()/"dyngrapheval-data/submissions/uci-full-aziik39n/jobs.tsv"
with receipt.open() as f, gzip.open(sys.stdout.buffer,"wt") as out:
    w=csv.writer(out)
    w.writerow(["cell","job","event","u","i","ts","official","online"])
    for row in csv.DictReader(f,delimiter="\t"):
        d=Path(row["run_dir"])
        cell=row["cell"]
        verify(d,cell,"full","uci")
        with (d/"metrics.per_event.jsonl").open() as events:
            for line in events:
                x=json.loads(line)
                if x["history_policy"]=="online":
                    w.writerow([cell,row["job_id"],x["event_index"],x["src"],x["dst"],x["timestamp"],
                                x["standard_reciprocal_rank"],x["reciprocal_rank"]])
PY
.venv/bin/python - "$tmp" <<'PY'
import sys
import pandas as pd
import numpy as np
from scripts.uci_analysis import DATA,DEST,require
from scripts.submit_comment import GRID
from scripts.phase_three import events
d=pd.read_pickle(DATA/"datasets/tgbl_uci/ml_tgbl-uci.pkl")
e=pd.DataFrame(events(*(d[k].to_numpy() for k in ("u","i","ts")),50859))
x=pd.read_csv(sys.argv[1],compression="gzip")
require(sorted(x.cell.unique())==sorted(GRID),"Grid mismatch")
m=pd.read_csv(DEST/"models.csv",index_col=0)
for c,g in x.groupby("cell"):
    g=g.sort_values("event")
    require(np.array_equal(g.event,np.arange(8976)) and
            np.array_equal(g[["u","i","ts"]].values,d.iloc[50859:][["u","i","ts"]].values),"Wrong events")
    require(g.job.eq(5019601+4*int(c[1])+"ABCD".index(c[0])).all() and
            abs(g.official.mean()-m.loc[c[1],c[0]])<.000051,"Wrong run")
    require(np.array_equal(g.online.notna(),e[3]>0),"Eligibility mismatch")
x["outcome"]=np.where(e[1].to_numpy()[x.event],"return","discovery")
print(x.groupby(["outcome",x.cell.str[0]])[["official","online"]].mean().round(5))
PY
mv "$tmp" reports/uci/ranks.csv.gz
