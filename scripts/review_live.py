"""Mirror Athene metrics to a private MLflow server from a local terminal."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

from review_tracking import MlflowClient, publish


def watch(args, socket):
    ssh = ["ssh", "-S", socket, "-o", "ControlMaster=auto", "-o", "ControlPersist=120",
           "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15",
           "-o", "ServerAliveCountMax=2", *shlex.split(args.options), args.host]
    reader = Path(__file__).with_name("review_snapshot.py").read_text()
    command = "python3 - " + shlex.quote(args.directory)
    previous = {}
    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    print(f"Watching {args.host} every {args.interval}s. Ctrl-C stops only this watcher.", flush=True)
    try:
        while True:
            try:
                result = subprocess.run([*ssh, command], input=reader, stdout=subprocess.PIPE,
                                        text=True, check=True, timeout=100)
                lines = result.stdout.splitlines()
                if not lines:
                    print("Waiting for Reviews training runs.", flush=True)
                for line in lines:
                    try:
                        packet = json.loads(line)
                        uid = packet["tags"]["source_run"]
                        if previous.get(uid) != line:
                            publish(client, packet)
                            previous[uid] = line
                    except Exception as error:
                        print(f"MLflow sync will retry: {error}", flush=True)
            except (OSError, subprocess.SubprocessError) as error:
                print(f"SSH will retry: {error}", flush=True)
            time.sleep(args.interval)
    finally:
        if Path(socket).exists():
            subprocess.run(["ssh", "-S", socket, "-O", "exit", args.host],
                           stderr=subprocess.DEVNULL, timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("directory")
    parser.add_argument("--options", default="")
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    if args.interval < 5:
        parser.error("Poll interval must be at least five seconds")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    try:
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            watch(args, folder + "/ssh")
    except KeyboardInterrupt:
        print("Watcher stopped.")
