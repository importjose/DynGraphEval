"""Run local TGAT jobs in the foreground with one live line and a persistent log."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __package__:
    from .progress import Progress
else:
    from progress import Progress

ROOT = Path(__file__).resolve().parents[1]


def test_command(data, action, run):
    base = data / "runs/tgbl-wiki/tgat/seed0"
    if run:
        if Path(run).name != run or not run.startswith("local-full-A-"):
            raise ValueError("RUN must be a local-full-A-... directory name")
        folder = base / run
    else:
        ready = [p for p in base.glob("local-full-A-*/checkpoint.pkl")
                 if p.with_name("training_manifest.json").is_file()]
        if action == "test-resume":
            ready = [p for p in ready if p.with_name("test-scores-joint.sqlite").is_file()]
            if not ready:
                raise ValueError("No saved scores. Start with make test-full.")
            ready.sort(key=lambda p: p.with_name("test-scores-joint.sqlite").stat().st_mtime)
        if not ready:
            raise ValueError("No trained local condition A checkpoint found")
        folder = (ready[-1] if action == "test-resume" else max(ready, key=lambda p: p.stat().st_mtime)).parent
    checkpoint = folder / "checkpoint.pkl"
    if not checkpoint.is_file() or not (folder / "training_manifest.json").is_file():
        raise ValueError("Checkpoint or training receipt is missing")
    from hashlib import sha256
    receipt = json.loads((folder / "training_manifest.json").read_text())
    if sha256(checkpoint.read_bytes()).hexdigest() != receipt["artifacts"]["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint differs from training receipt")
    cache = folder / "test-scores-joint.sqlite"
    if action == "test-resume" and not cache.is_file():
        raise ValueError("No saved test scores for this run. Start with make test-full.")
    mode = "quick" if action == "test-quick" else "full"
    out = folder / "evaluations" / (mode + datetime.datetime.now().strftime("-%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True)
    cmd = [sys.executable, "-u", "hpc/eval.py", "--standalone", "--model", "tgat",
           "--dataset", "tgbl-wiki", "--seed", "0", "--checkpoint", str(checkpoint),
           "--score-cache", str(cache), "--datasets_dir", str(data / "datasets"),
           "--neg_cache_dir", str(data / "neg_cache"), "--results_dir", str(out),
           "--output", str(out / "metrics.json")]
    if mode == "quick":
        cmd.append("--quick-test")
    print(f"{folder.name} | {'Exploratory 5% sample' if mode == 'quick' else 'Full test'}", flush=True)
    return cmd, out / "run.log"


def follow(process, log):
    state = Progress()
    print("Log:", log, flush=True)
    live = sys.stdout.isatty()
    with log.open(errors="replace") as stream:
        while True:
            status = process.poll()
            for line in stream:
                state.update(line)
            if live:
                print("\r\033[K" + state.render(shutil.get_terminal_size().columns - 1),
                      end="", flush=True)
            if status is not None:
                break
            time.sleep(0.5)
    if live:
        print()
    if status:
        raise SystemExit(f"Job stopped (exit {status}). Details in {log}")
    path = log.with_name("metrics.json")
    result = json.loads(path.read_text())
    print("Standard MRR", result["standard_mrr"], "| Frozen", result["recency_frozen"]["mrr"],
          "| Online", result["recency_online"]["mrr"])
    print("Results:", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("local-full", "local-resume", "local-mlflow", "test-quick",
                                           "test-full", "test-resume"))
    parser.add_argument("--device", choices=("cpu", "mps", "hybrid"), default="cpu")
    parser.add_argument("--run", default="")
    parser.add_argument("--condition", choices=list("ABCD"))
    parser.add_argument("--seed", choices=["0", "1", "2"])
    args = parser.parse_args()
    data = Path(os.environ.get("DATA_DIR", ROOT / "data")).resolve()
    if args.device != "cpu" and args.action not in ("local-full", "local-mlflow"):
        parser.error("MPS and hybrid are supported for fresh local-full and local-mlflow jobs only")
    os.environ.update(DATA_DIR=str(data), TGAT_DEVICE=args.device, PYTHONUNBUFFERED="1")
    if args.action.startswith("test-"):
        os.environ["TGAT_SCORING"] = "joint"
        try:
            cmd, log = test_command(data, args.action, args.run)
        except ValueError as exc:
            parser.error(str(exc))
        with log.open("x") as output:
            process = subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT, cwd=ROOT)
    else:
        cmd = ["bash", "scripts/local_tgat_full.sh"]
        if args.action == "local-mlflow":
            if not args.condition or args.seed is None:
                parser.error("Supply CONDITION=A/B/C/D and SEED=0/1/2")
            cmd += ["--tracked", args.condition, args.seed]
        if args.action == "local-resume":
            cmd += ["--resume", args.run]
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, cwd=ROOT)
        for line in process.stdout:
            if line.startswith("[local] "):
                log = Path(line.strip()[8:])
                break
            print(line, end="", flush=True)
        else:
            raise SystemExit(process.wait() or 1)
    try:
        follow(process, log)
    except KeyboardInterrupt:
        print(f"\nInterrupted. Log: {log}")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
