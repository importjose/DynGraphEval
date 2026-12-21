"""Sent over SSH on stdin. Only standard-library imports on the login node."""
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path


def snapshot(root, run):
    uid = (run / "mlflow_run_id").read_text().strip()
    final = root / "review-exports" / (uid + ".json")
    if final.is_file():
        return json.loads(final.read_text())
    phase = (run / "status").read_text().strip()
    uri = (run / "mlflow.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
        db.execute("BEGIN")
        name, start = db.execute(
            "SELECT name,start_time FROM runs WHERE run_uuid=?", (uid,)).fetchone()
        tags = dict(db.execute("SELECT key,value FROM tags WHERE run_uuid=?", (uid,)))
        params = dict(db.execute("SELECT key,value FROM params WHERE run_uuid=?", (uid,)))
        history = db.execute(
            "SELECT key,value,timestamp,step FROM metrics WHERE run_uuid=? ORDER BY timestamp,key,step",
            (uid,)).fetchall()
    if tags.get("attempt") != run.name:
        raise ValueError("Waiting for training tags")
    tags = {k: v for k, v in tags.items() if not k.startswith("mlflow.")}
    tags.update(source_run=uid, slurm_id=run.name, result_dir=str(run), phase=phase)
    return dict(tags=tags, params=params, history=history, name=name, start=start, end=None)


def collect(root):
    if not root.is_dir():
        raise FileNotFoundError(str(root))
    for marker in (root / "runs/tgbl-review").glob("*/seed*/[0-9]*/mlflow_run_id"):
        try:
            packet = snapshot(root, marker.parent)
            print(json.dumps(packet))
        except (OSError, sqlite3.Error, ValueError, TypeError) as error:
            print("Skipping {}: {}".format(marker.parent.name, error), file=sys.stderr)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
