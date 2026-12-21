"""Replay cold destinations from the bounded wiki benchmark without training."""
import argparse
from pathlib import Path

import numpy as np
import torch
from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset

from models.tgat.model import TGATModel
from src.TGB_TPNet.utils.tgb_paths import tgb_root
from src.TGB_TPNet.utils.tgat_device import tgat_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    device = torch.device(tgat_device(torch))
    root = args.data / "runs/tgbl-wiki/tgat/seed0"
    checkpoint = args.checkpoint or max(
        root.glob("local-bench-mps-*/checkpoint.pkl"), key=lambda p: p.stat().st_mtime, default=None)
    if checkpoint is None:
        parser.error("No MPS benchmark checkpoint. Run make bench DEVICE=mps first.")
    print(f"Checking {device} with {checkpoint}", flush=True)
    dataset = PyGLinkPropPredDataset(name="tgbl-wiki", root=tgb_root(args.data / "datasets"))
    dataset.load_test_ns()
    data = dataset.get_TemporalData()
    train = data[dataset.train_mask][:10000]
    val = data[dataset.val_mask][:500]
    test = data[dataset.test_mask][:500]
    model = TGATModel(str(checkpoint), int(max(data.src.max(), data.dst.max())) + 1,
                      data.msg.shape[1], train, val, test, device)
    model.load_checkpoint()
    model.warmup()
    model.backbone.eval()
    model.link_predictor.eval()
    # Wiki is bipartite with zero node features. All unseen destinations
    # have identical inputs. Equal timestamps must not expose future edges.
    seen = set(train.dst.tolist() + val.dst.tolist())
    pending = set()
    previous = None
    queries = pairs = 0
    with torch.no_grad():
        for i, (src, dst, timestamp) in enumerate(zip(test.src.tolist(), test.dst.tolist(), test.t.tolist())):
            if timestamp != previous:
                seen.update(pending)
                pending.clear()
                previous = timestamp
            pending.add(dst)
            if dst in seen:
                continue
            ids = dataset.negative_sampler.query_batch(
                test.src[i:i+1], test.dst[i:i+1], test.t[i:i+1], split_mode="test")[0]
            cold = np.array([int(n) not in seen for n in ids], dtype=bool)
            if not cold.any():
                continue
            pos, neg = model._score_query(src + 1, dst + 1, timestamp, np.asarray(ids) + 1)
            if not np.isfinite(pos) or not np.isfinite(neg).all() or not (neg[cold] == pos).all():
                raise RuntimeError(f"Broken tie or nonfinite score at event {i} on {device}")
            queries += 1
            pairs += int(cold.sum())
    if not queries:
        raise RuntimeError("No cold queries tested")
    print(f"{model.scoring_mode} on {device} passed {queries} queries and {pairs} exact ties")


if __name__ == "__main__":
    main()
