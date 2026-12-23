"""Stream two missing Reviews summaries and compact paired ranks from Athene."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zlib

REMOTE = r'''
import array, base64, csv, hashlib, json, sys, zlib
from pathlib import Path

root = Path.home()/"dyngrapheval-data"
runs = root/"runs/tgbl-review"
new = {}
for file in (root/"submissions").glob("review-*/jobs.tsv"):
    with file.open() as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            if r.get("condition") in ("A","B") and r.get("seed")=="0":
                job = int(r["job_id"])
                if job > 5018422:
                    new[r["condition"]] = max(job, new.get(r["condition"],0))
if len(new)!=2:
    raise SystemExit("No new A0/B0 receipts found. Check submissions/review-*/jobs.tsv")
jobs=[new["A"],new["B"],*range(5016127,5016137)]
def send(data):
    return base64.b64encode(zlib.compress(data,3)).decode()
def check(ok, text):
    if not ok: raise SystemExit(f"{job}: {text}")
identity=None
for j, job in enumerate(jobs):
    seed,i=divmod(j,4)
    model="tgat_no_enc" if i%2 else "tgat"
    cell="ABCD"[i]+str(seed)
    run=runs/model/f"seed{seed}"/str(job)
    print(cell,job,"checking",file=sys.stderr,flush=True)
    status=(run/"status").read_text().strip()
    check(status=="COMPLETE","status="+repr(status))
    raw=(run/"metrics.json").read_bytes()
    m=json.loads(raw)
    check(m["dataset"]=="tgbl-review" and int(m["job_id"])==job and m["model"]==model
          and m["actual_seed"]==seed and m["training_negative_policy"]==("historical" if i>=2 else "nonhistorical_random")
          and m["n_test"]==728919 and m["dataset_identity"]["product_offset"]==352637,"identity mismatch")
    files={}
    if j<2:
        manifest=(run/"manifest.json").read_bytes()
        check(json.loads(manifest)["status"]=="succeeded","manifest not succeeded")
        with (run/"checkpoint.pkl").open("rb") as f:
            check(hashlib.file_digest(f,"sha256").hexdigest()==m["checkpoint_sha256"],"checkpoint mismatch")
        files={"metrics.json":send(raw),"manifest.json":send(manifest),"status":send(b"COMPLETE\n")}
    n=728919
    ranks=array.array("H",[0])*(2*n)
    digest=hashlib.sha256()
    keys=hashlib.sha256()
    with (run/"metrics.per_event.jsonl").open("rb") as f:
        for line in f:
            digest.update(line)
            if b'"online"' not in line: continue
            x=json.loads(line)
            if x["history_policy"]!="online": continue
            k=x["event_index"]
            check(0<=k<n and ranks[k]==0,"event mismatch")
            ranks[k]=int(2*x["standard_rank"])
            ranks[n+k]=int(2*(x["rank"] or 0))
            keys.update(repr((k,x["src"],x["dst"],x["timestamp"],x["candidate_sha256"])).encode())
    check(digest.hexdigest()==m["per_event_artifact"]["sha256"] and all(ranks[:n]),"event hash/count mismatch")
    if identity is None: identity=keys.digest()
    check(keys.digest()==identity,"candidate or event mismatch")
    if sys.byteorder!="little": ranks.byteswap()
    print(json.dumps([job,hashlib.sha256(raw).hexdigest(),files,send(ranks.tobytes())]),flush=True)
'''


def main():
    import numpy as np
    root=Path("data/runs/tgbl-review")
    dest=Path("reports/review")
    dest.mkdir(parents=True,exist_ok=True)
    def decode(s):
        return zlib.decompress(base64.b64decode(s))
    cmd=["ssh","delgadoj2020@athene-login.hpc.fau.edu",
         "cd ~/projects/DynGraphEval && .venv/bin/python -B -"]
    result=subprocess.run(cmd,input=REMOTE.encode(),stdout=subprocess.PIPE,check=True)
    rows=[json.loads(line) for line in result.stdout.splitlines() if line.startswith(b"[")]
    if len(rows)!=12:
        raise ValueError("Expected 12 verified runs")
    saved={}
    streams=set()
    pending=[]
    for j,(job,digest,files,packed) in enumerate(rows):
        seed,i=divmod(j,4)
        folder=root/("tgat_no_enc" if i%2 else "tgat")/f"seed{seed}"/str(int(job))
        raw=decode(files["metrics.json"]) if files else (folder/"metrics.json").read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError(f"Local summary differs for {job}")
        m=json.loads(raw)
        streams.add((m["training_mask_sha256"],m["dataset_identity"]["processed_fingerprint"]))
        a=np.frombuffer(decode(packed),dtype="<u2").reshape(2,728919)
        for values,expected in zip(a,[m["standard_mrr"],m["recency_online"]["mrr"]]):
            if abs((2.0/values[values>0]).mean()-expected)>.000051:
                raise ValueError(f"Rank mismatch for {job}")
        saved["ABCD"[i]+str(seed)]=a
        for name in ("metrics.json","manifest.json","status") if files else ():
            pending.append((folder/name,decode(files[name])))
    if len(streams)!=1:
        raise ValueError("Data or mask mismatch")
    for path,content in pending:
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and path.read_bytes()!=content:
            raise ValueError(f"Existing file differs: {path}")
        if not path.exists():
            path.write_bytes(content)
    with tempfile.NamedTemporaryFile(dir=dest,delete=False) as f:
        np.savez_compressed(f,jobs=[r[0] for r in rows],**saved)
    Path(f.name).replace(dest/"paired-ranks.npz")
    print("Verified 12 Amazon runs. Replacement jobs:", rows[0][0],rows[1][0])
    print("Saved reports/review/paired-ranks.npz (twice the rank, zero if excluded)")


if __name__=="__main__":
    main()
