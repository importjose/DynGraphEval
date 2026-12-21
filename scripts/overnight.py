"""Test saved hybrid seed-2 checkpoints with legacy CPU scoring, two at a time."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_for(data, condition):
    model = "tgat" if condition in "AC" else "tgat_no_enc"
    policy = "nonhistorical_random" if condition in "AB" else "historical"
    base = data / "runs/tgbl-wiki" / model / "seed2"
    matches = list(base.glob(f"local-hybrid-{condition}-*/checkpoint.pkl"))
    if len(matches) != 1:
        raise SystemExit(f"{condition}2 expected one hybrid checkpoint, found {len(matches)}")
    path = matches[0]
    receipt = json.loads(path.with_name("training_manifest.json").read_text())
    r = receipt["identity"]
    if not (receipt["status"] == "succeeded" and r["actual_seed"] == r["requested_seed"] == 2
            and r["variant"] == model and r["dataset"] == "tgbl-wiki"
            and r["negative_policy"] == policy and r["training_device"] == "cpu"
            and r["validation_device"] == "mps" and r["validation_scoring"] == "joint"
            and digest(path) == receipt["artifacts"]["checkpoint"]["sha256"]):
        raise SystemExit(f"{condition}2 checkpoint or receipt mismatch")
    return path


def verified(out, checkpoint):
    try:
        m = json.loads((out / "metrics.json").read_text())
        s = json.loads((out / "strict_novelty.json").read_text())
        return (m["actual_seed"] == 2 and m["test_device"] == "cpu"
                and m["tgat_scoring"] == "legacy" and m["test_scope"] == "full"
                and m["model"] == checkpoint.parents[2].name
                and m["checkpoint_path"] == str(checkpoint)
                and s["n_test"] == 23621 and m["standard_mrr"] == s["standard_mrr"]
                and digest(checkpoint) == m["checkpoint_sha256"] == s["checkpoint_sha256"]
                and m["per_event_artifact"]["n_records"] == 2 * s["n_test"]
                and digest(out / "metrics.per_event.jsonl") == m["per_event_artifact"]["sha256"])
    except (OSError, KeyError, TypeError, ValueError):
        return False


def eval_command(data, checkpoint, out):
    return [sys.executable, "-u", "hpc/eval.py", "--standalone",
            "--model", checkpoint.parents[2].name, "--seed", "2", "--dataset", "tgbl-wiki",
            "--checkpoint", str(checkpoint), "--score-cache", str(out / "scores.sqlite"),
            "--datasets_dir", str(data / "datasets"), "--neg_cache_dir", str(out / "neg_cache"),
            "--results_dir", str(out), "--output", str(out / "metrics.json")]


def schedule(pending, launch, check, report, interval=2):
    active = {}
    failed = []
    try:
        while pending or active:
            for name, worker in list(active.items()):
                code = worker.poll()
                if code is None:
                    continue
                del active[name]
                if code == 0 and check(name):
                    report(f"{name}2 completed and verified")
                else:
                    failed.append(name)
                    report(f"{name}2 failed. See {name}2.log")
            while pending and len(active) < 2:
                name = pending.pop(0)
                report(f"Starting {name}2")
                active[name] = launch(name)
            if active:
                time.sleep(interval)
    finally:
        for worker in active.values():
            if worker.poll() is None:
                try:
                    os.killpg(worker.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for worker in active.values():
            worker.wait()
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    data = args.data.resolve()
    folder = data / "overnight-cpu"
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "queue.lock").open("a")
    if not args.plan:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("CPU queue is already running.")

    def report(message):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + message
        print(line, flush=True)
        if not args.plan:
            with (folder / "queue.log").open("a") as log:
                print(line, file=log)

    checkpoints = {name: checkpoint_for(data, name) for name in "ABCD"}

    def completed(name):
        return verified(folder / f"{name}2", checkpoints[name])

    def launch(name):
        out = folder / f"{name}2"
        out.mkdir(exist_ok=True)
        env = dict(os.environ, DATA_DIR=str(data), TGAT_DEVICE="cpu", TGAT_SCORING="legacy",
                   PYTHON_BIN=sys.executable, METRICS=str(out / "metrics.json"),
                   DATASETS=str(data / "datasets"))
        with (folder / f"{name}2.log").open("a") as log:
            return subprocess.Popen(
                ["bash", "-c", '"$@" && exec "$PYTHON_BIN" scripts/study_results.py "$METRICS" "$DATASETS"',
                 "overnight", *eval_command(data, checkpoints[name], out)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(lock.fileno(),))

    pending = [name for name in "ABCD" if not completed(name)]
    report("Test only, legacy CPU scoring. Pending: " +
           (", ".join(name + "2" for name in pending) or "none"))
    if args.plan or not pending:
        return
    report(f"Logs: {folder}")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    failed = schedule(pending, launch, completed, report)
    if failed:
        raise SystemExit("Failed conditions: " + ", ".join(failed))
    report("All four CPU seed-2 results verified.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Stopped. Rerunning skips completed jobs and reuses cached scores.")
