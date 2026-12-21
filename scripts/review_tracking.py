"""Transfer live and completed Reviews runs without moving databases or per-event files."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Metric, Param

EXPERIMENT = "dyngrapheval-review"


def export(run):
    metrics = json.loads((run / "metrics.json").read_text())
    with (run / "checkpoint.pkl").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if not (metrics["dataset"] == "tgbl-review" and metrics["n_test"] == 728919
            and metrics["dataset_identity"]["product_offset"] == 352637
            and metrics["per_event_artifact"]["n_records"] == 2 * 728919
            and metrics["test_device"] == "cuda:0" and metrics["tgat_scoring"] == "joint"
            and digest == metrics["checkpoint_sha256"]):
        raise ValueError("Incomplete or mismatched Reviews result")
    client = MlflowClient(tracking_uri=f"sqlite:///{run}/mlflow.db")
    uid = (run / "mlflow_run_id").read_text().strip()
    source = client.get_run(uid)
    if (source.info.status != "FINISHED" or source.data.tags["attempt"] != run.name
            or int(source.data.params["seed"]) != metrics["actual_seed"]):
        raise ValueError("Training and test runs do not match")
    tags = {k: v for k, v in source.data.tags.items() if not k.startswith("mlflow.")}
    tags.update(source_run=uid, slurm_id=run.name, checkpoint_sha256=digest, result_dir=str(run))
    scores = {f"test_{k}": metrics[k] for k in
              ("standard_mrr", "standard_mrr_return", "standard_mrr_explore", "n_test")}
    for policy in ("online", "frozen"):
        result = metrics[f"recency_{policy}"]
        scores[f"test_{policy}_mrr"] = result["mrr"]
        for cohort in ("return", "explore"):
            scores[f"test_{policy}_{cohort}_mrr"] = result[cohort]["mrr"]
    timestamp = int((run / "metrics.json").stat().st_mtime * 1000)
    client.log_batch(uid, metrics=[Metric(k, v, timestamp, 0) for k, v in scores.items()])
    history = [[m.key, m.value, m.timestamp, m.step] for key in client.get_run(uid).data.metrics
               for m in client.get_metric_history(uid, key)]
    packet = dict(tags=tags, params=source.data.params, history=history,
                  name=source.info.run_name, start=source.info.start_time, end=timestamp)
    folder = run.parents[4] / "review-exports"
    folder.mkdir(exist_ok=True)
    path = folder / f"{uid}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(packet))
    tmp.replace(path)
    print("Ready for MLflow sync", path)


def sync(folder):
    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    files = sorted(folder.glob("*.json"))
    if not files:
        print("No completed Reviews runs available yet.")
        return
    for path in files:
        publish(client, json.loads(path.read_text()), path.stem)


def publish(client, packet, expected_uid=None):
    tags = dict(packet["tags"])
    uid = tags["source_run"]
    if not (len(uid) == 32 and uid.isalnum() and expected_uid in (None, uid)):
        raise ValueError("Invalid source run")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    eid = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
    matches = client.search_runs([eid], f"tags.source_run = '{uid}'")
    if any(r.info.status == "FINISHED" for r in matches):
        return
    if packet["end"] is not None:
        tags["phase"] = "complete"
    target = matches[0] if matches else client.create_run(
        eid, tags=tags, run_name=packet["name"], start_time=packet["start"])
    rid = target.info.run_id
    for key, value in tags.items():
        if target.data.tags.get(key) != value:
            client.set_tag(rid, key, value)
    params = [Param(k, v) for k, v in packet["params"].items() if k not in target.data.params]
    # Compare full point identities so restarting the watcher or running the
    # original final sync never replays already imported epoch history.
    seen = {(m.key, m.timestamp, m.step) for key in target.data.metrics
            for m in client.get_metric_history(rid, key)}
    history = [Metric(k, v, ts, step) for k, v, ts, step in packet["history"]
               if (k, ts, step) not in seen]
    if params:
        client.log_batch(rid, params=params)
    for i in range(0, len(history), 500):
        client.log_batch(rid, metrics=history[i:i + 500])
    if packet["end"] is not None:
        client.set_terminated(rid, end_time=packet["end"])
    elif tags["phase"].startswith("FAILED") and target.info.status != "FAILED":
        client.set_terminated(rid, status="FAILED")
    print(packet["name"], tags["phase"], f"+{len(history)} metrics", rid, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "sync"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (export if args.action == "export" else sync)(args.directory.resolve())
