"""Stream only the A/C weights and metrics. No remote archive or pickle loading."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

HOST = "delgadoj2020@athene-login.hpc.fau.edu"


def selected():
    for dataset, jobs in [('review', [5019596,5016127,5016129,5016131,5016133,5016135]),
                          ('uci', range(5019601,5019613,2))]:
        for j, job in enumerate(jobs):
            yield f"tgbl-{dataset}/tgat/seed{j//2}/{job}", j//2, j%2


def main():
    paths = [f"{folder}/{name}" for folder,_,_ in selected()
             for name in ("metrics.json","checkpoint.pkl")]
    cmd = "cd ~/dyngrapheval-data/runs && tar -czf - " + " ".join(paths)
    raw = subprocess.check_output(["ssh",HOST,cmd])
    pending = {}
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as archive:
        for folder, seed, historical in selected():
            meta, weights = (archive.extractfile(folder+"/"+name).read()
                             for name in ("metrics.json","checkpoint.pkl"))
            m = json.loads(meta)
            policy = "historical" if historical else "nonhistorical_random"
            if (m["dataset"] != folder.split("/")[0] or str(m["job_id"]) != folder.split("/")[-1]
                    or m["model"] != "tgat" or m["actual_seed"] != seed
                    or m["training_negative_policy"] != policy
                    or hashlib.sha256(weights).hexdigest() != m["checkpoint_sha256"]):
                raise ValueError(folder)
            root = Path("reports/swap/weights")/folder
            original = Path("data/runs")/folder/"metrics.json"
            if original.exists() and original.read_bytes()!=meta:
                raise ValueError(f"Metrics changed for {folder}")
            pending[root/"metrics.json"] = meta
            pending[root/"checkpoint.pkl"] = weights
    for path, blob in pending.items():
        if path.exists() and path.read_bytes()!=blob:
            raise ValueError(f"Existing file differs at {path}")
    for path, blob in pending.items():
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            path.write_bytes(blob)
    print(f"Verified 12 checkpoints and summaries ({len(raw)/2**20:.1f} MiB transferred)")


if __name__ == "__main__":
    main()
