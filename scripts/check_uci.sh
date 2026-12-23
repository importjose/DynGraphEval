#!/usr/bin/env bash
# Run on the Mac. All large artifacts stay on Athene.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reports/uci
report=$(mktemp reports/uci/check-XXXXXXXX)
echo "Saving report in $PWD/$report"
ssh delgadoj2020@athene-login.hpc.fau.edu 'cd ~/projects/DynGraphEval-uci && .venv/bin/python -B -' <<'PY' | tee "$report"
import csv, hashlib, json, shutil, sqlite3, subprocess
from pathlib import Path
from contextlib import closing
from scripts.submit_comment import GRID, verify

root = Path.home() / "dyngrapheval-data"
receipts = list(root.glob("submissions/uci-full-*/jobs.tsv"))
if not receipts:
    raise SystemExit("No UCI production receipts found")
batch = max(receipts, key=lambda p:p.stat().st_mtime)
with batch.open() as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
print("Receipt",batch,"Free GiB",round(shutil.disk_usage(root).free/2**30,2))
if not rows or not all(r["job_id"].isdigit() for r in rows):
    raise SystemExit("Missing or invalid job IDs")
jobs = [r["job_id"] for r in rows]
account = subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(jobs),
    "-o","JobID,State,ExitCode,Elapsed"],text=True)
states = {s[0]:s[1:] for line in account.splitlines() if (s:=line.split("|"))}
def require(ok,reason):
    if not ok: raise ValueError(reason)
passed = []
identities = set()
for r in rows:
    cell,job,d = r["cell"],r["job_id"],Path(r["run_dir"])
    state = states.get(job,["UNKNOWN"])
    print(cell, job, *state, end=" ",flush=True)
    try:
        read = lambda name:(d/name).read_text().strip()
        require(read("status")=="COMPLETE", "status="+repr(read("status")))
        require(state[:2]==["COMPLETED","0:0"],"check Slurm accounting")
        require(read("mode")=="uci-full" and read("uci_cell")==cell, "wrong run")
        require(json.loads(read("manifest.json"))["status"]=="succeeded","manifest failed")
        verify(d,cell,"full","uci")
        m=json.loads(read("metrics.json"))
        require(str(m["job_id"])==job, "job ID mismatch")
        with (d/"checkpoint.pkl").open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==m["checkpoint_sha256"],"checkpoint hash")
        with closing(sqlite3.connect((d/"scores.sqlite").as_uri()+"?mode=ro",uri=True)) as db:
            require(db.execute("pragma quick_check").fetchall()==[("ok",)],"SQLite integrity")
            require(db.execute("select count(*) from scores").fetchone()[0]>=8959,"missing scores")
        seen=set()
        digest=hashlib.sha256()
        with (d/"metrics.per_event.jsonl").open() as f:
            for line in f:
                x=json.loads(line)
                key=(x["history_policy"],x["event_index"])
                require(key not in seen and key[0] in ("online","frozen") and 0<=key[1]<8976,"event IDs")
                seen.add(key)
                digest.update(repr((key,x["src"],x["dst"],x["timestamp"],x["candidate_sha256"])).encode())
        require(len(seen)==17952,"incomplete event records")
        identities.add((r["revision"],m["dataset_identity"]["processed_fingerprint"],
                        m["training_mask_sha256"],digest.hexdigest()))
        print("PASS", "MRR",m["standard_mrr"])
        passed.append(cell)
    except Exception as e:
        print("CHECK",type(e).__name__,str(e)[:230])
ok = sorted(passed)==sorted(GRID) and len(set(jobs))==len(rows)==12 and len(identities)==1
print(len(passed),"individual passes. Missing or failed:",sorted(set(GRID)-set(passed)))
print("Distinct revision/data/mask/event combinations:",len(identities))
print("UCI GRID VERIFIED" if ok else "NEEDS REVIEW")
raise SystemExit(0 if ok else 1)
PY
