"""Summarize matched TGAT jobs using a shared CPU test scorer."""
import json
import re
import sys
from pathlib import Path


def summary(folder):
    schedule = json.loads((folder / "sampling.json").read_text())
    metrics = json.loads((folder / "metrics.json").read_text())
    log = (folder / "run.log").read_text()
    if metrics.get("tgat_scoring") != "joint" or "Device: cpu" not in log.split("[eval]")[-1]:
        raise ValueError("Expected joint CPU test scoring")
    losses = re.findall(r"Epoch: \d+, lr: [^,]+, train loss: ([\d.]+)", log)
    train = re.findall(r"train mrr: ([\d.]+)", log)
    if len(losses) != len(schedule["epochs"]) or len(train) != len(losses):
        raise ValueError("Missing epoch metrics")
    best = re.search(r"Best val mrr: [\d.]+\s+\(epoch (\d+)\)", log)
    if not best or int(best[1]) != len(losses):
        raise ValueError("Expected a fixed final epoch")
    return schedule, losses, train, re.findall(r"validate mrr: ([\d.]+)", log)[-1], metrics["standard_mrr"]


def compare(cpu, mps):
    a, b = summary(cpu), summary(mps)
    if a[0] != b[0]:
        raise ValueError("Training schedules or validation samples differ")
    print("Epoch   CPU loss   MPS loss   CPU train MRR  MPS train MRR")
    for i, row in enumerate(zip(a[1], b[1], a[2], b[2]), 1):
        print(f"{i:5} {row[0]:>10} {row[1]:>10} {row[2]:>13} {row[3]:>13}")
    print(f"Final validation MRR   CPU {a[3]}   MPS {b[3]}")
    print(f"Test MRR on CPU   CPU-trained {a[4]:.4f}   MPS-trained {b[4]:.4f}   difference {b[4]-a[4]:+.4f}")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
