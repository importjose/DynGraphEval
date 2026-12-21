"""Follow a job's saved tqdm stream without printing the individual log records."""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

EPOCH = re.compile(r"Epoch (\d+)/(\d+)")
BATCH = re.compile(r"\|\s*(\d+)/(\d+)\s+\[([^\],]+)")
LOSS = re.compile(r"loss: ([\d.]+)")
MRR = re.compile(r"running mrr: ([\d.]+)")


class Progress:
    def __init__(self):
        self.phase = "Starting"
        self.epoch = ""
        self.batch = None
        self.metric = ""
        self.done = False

    def change(self, phase):
        self.phase, self.batch, self.metric = phase, None, ""

    def update(self, line):
        if match := EPOCH.search(line):
            self.epoch = match.group(0)
            self.change("Train")
        elif "Validating (" in line and "batches" in line:
            self.change("Validation")
        elif line.startswith("[eval]"):
            self.change("Test")
        elif line.startswith("[1/2] Standard"):
            self.change("Standard")
        elif line.startswith("[Recency:"):
            self.change("Recency " + line.split(":", 1)[1].split("]")[0])
        elif "Results saved to:" in line:
            self.change("Complete")
            self.done = True
        elif "Traceback (most recent call last)" in line or line.startswith("ERROR:"):
            self.change("Error - see run.log")
            self.done = True
        if match := BATCH.search(line):
            self.batch = int(match[1]), int(match[2]), match[3]
            if m := MRR.search(line):
                self.metric = "MRR " + m[1]
            elif m := re.search(r"mrr=([\d.]+)", line):
                self.metric = "MRR " + m[1]
            elif m := LOSS.search(line):
                self.metric = "loss " + m[1]

    def render(self, width):
        label = f"{self.epoch} {self.phase}".strip()
        if self.batch:
            n, total, timing = self.batch
            frac = n / max(total, 1)
            info = f"{n}/{total} {frac:4.0%} {self.metric} {timing}"
            size = min(30, max(0, width - len(label) - len(info) - 4))
            filled = int(size * frac)
            bar = "[" + "#" * filled + "-" * (size - filled) + "] " if size else ""
            label += " " + bar + info
        return label[:width]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("data/runs"))
    parser.add_argument("--log", type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    log = args.log or max(args.runs.glob("*/*/seed*/local-full-*/run.log"),
                          key=lambda p: p.stat().st_mtime, default=None)
    if not log or not log.is_file():
        parser.error("No full local job found. Provide --log PATH to inspect another run.")
    live = sys.stdout.isatty() and not args.once
    state = Progress()
    if live:
        print(f"{log.parent.name}  |  Ctrl+C closes this viewer only")
    try:
        with log.open(encoding="utf-8", errors="replace") as stream:
            while True:
                for line in stream:
                    state.update(line)
                manifest = log.with_name("manifest.json")
                try:
                    receipt = json.loads(manifest.read_text())
                    if receipt["status"] == "failed":
                        interrupted = receipt.get("failure", {}).get("exit_code") == 130
                        state.change("Stopped" if interrupted else "Failed - see run.log")
                        state.done = True
                except (FileNotFoundError, json.JSONDecodeError, KeyError):
                    pass
                width = shutil.get_terminal_size().columns - 1 if live else 100
                print(("\r\033[K" if live else "") + state.render(width), end="", flush=True)
                if state.done or not live:
                    break
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    print()


if __name__ == "__main__":
    main()
