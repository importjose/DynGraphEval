"""Check shared output storage before TGAT submission and execution."""
import shutil
import sys
from pathlib import Path


def check_space(root, mode, jobs=1):
    # Planning allowances, not reservations. Check again when jobs leave the queue.
    per_job_mib = {"review": 1024, "uci-full": 256, "uci-pilot": 64}
    required = (2048 + jobs * per_job_mib[mode]) * 1024**2
    root = Path(root).resolve()
    while not root.exists():
        root = root.parent
    available = shutil.disk_usage(root).free
    message = (f"{root}: {available / 2**30:.2f} GiB free, "
               f"{required / 2**30:.2f} GiB required for {jobs} {mode} job(s)")
    if available < required:
        raise SystemExit("Insufficient output storage: " + message)
    print(message, flush=True)


if __name__ == "__main__":
    check_space(sys.argv[1], sys.argv[2], int(sys.argv[3]))
