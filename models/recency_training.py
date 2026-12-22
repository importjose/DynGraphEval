"""Controlled TGAT training helpers copied beside the isolated vendor trainer."""
import json
import hashlib
from pathlib import Path

import numpy as np

from recency_sampling import build_schedule


def validation_batches(batches, mode):
    """Sample one intact canonical batch per 20 consecutive batches.

    Randomize independently within each stratum with a fixed study-wide RNG.
    Indices still reference the original split and full neighbor history.
    """
    if mode not in ("stratified5", "full", "smoke_prefix"):
        raise ValueError("Unknown validation mode: " + mode)
    if not batches:
        raise ValueError("Empty validation split")
    selected = batches
    if mode == "stratified5":
        rng = np.random.default_rng(0)
        selected = [batches[rng.integers(start, min(start + 20, len(batches)))]
                    for start in range(0, len(batches), 20)]
    ids = np.concatenate([np.asarray(batch, dtype="<i8") for batch in selected])
    return selected, {
        "mode": mode, "events": len(ids), "batches": len(selected),
        "indices_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "sampling_seed": 0 if mode == "stratified5" else None,
    }


def validation_comparison(batches, val_metrics, metric, epoch):
    """Read the fixed subset from event-weighted full validation at no extra scoring cost."""
    selected, metadata = validation_batches(batches, "stratified5")
    indices = np.concatenate([np.asarray(batch) for batch in selected])
    scores = np.asarray([row[metric] for row in val_metrics])
    if len(scores) != sum(map(len, batches)):
        raise ValueError("Expected one metric record per validation event")
    return {
        "epoch": epoch, "full_mrr": float(scores.mean()),
        "sample_mrr": float(scores[indices].mean()), **metadata,
    }


class ControlledTraining:
    def __init__(self, args, policy, output):
        if (args.model_name != "TGAT" or args.num_runs != 1 or args.train_neg_num != 1
                or args.train_loss_type != "pointwise" or args.use_random_projection):
            raise ValueError("Controlled TGAT requires one run, one negative, pointwise BCE and no projections")
        self.path = Path(output)
        if not self.path.is_absolute() or self.path.exists():
            raise ValueError("TGAT_SCHEDULE_PATH must be a fresh absolute path")
        self.policy = policy
        self.seed = args.seed
        self.epochs = []
        self.validation = None
        self.recovery = None

    def start(self, data, stop, epoch):
        # Smoke runs use exactly the timestamp-complete prefix used by the loader.
        self.schedule = build_schedule(
            data.src_node_ids[:stop], data.dst_node_ids[:stop],
            data.node_interact_times[:stop], self.policy, self.seed, epoch=epoch)
        if not self.schedule.mask.any():
            raise ValueError("No eligible positives in training prefix")
        self.sizes = []

    def batch(self, indices, sources, times):
        keep = self.schedule.mask[indices]
        if not keep.any():
            return None
        self.sizes.append(int(keep.sum()))
        return keep, sources[keep], self.schedule.negatives[indices[keep]], times[keep]

    def finish(self):
        retained = sum(self.sizes)
        if retained != self.schedule.mask.sum():
            raise RuntimeError("Training loader did not cover the scheduled examples")
        self.epochs.append(dict(self.schedule.metadata, epoch=len(self.epochs),
                                optimizer_steps=len(self.sizes), retained_events=retained))
        self.write_receipt()

    def write_receipt(self):
        payload = dict(self.epochs[0], epochs=self.epochs, validation=self.validation)
        if self.recovery:
            payload["recovery"] = self.recovery
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(self.path)

    def mean(self, values):
        return float(np.average(values, weights=self.sizes))

    @staticmethod
    def retain_logits(logits, keep):
        import torch
        return logits[torch.as_tensor(keep, device=logits.device)]


def recover_local_a(controlled, source, args, data, stop, model, optimizer, stopping):
    """Restore a local condition A snapshot taken before its validation step."""
    import random
    import torch

    source = Path(source).resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    identity = manifest["identity"]
    if (identity["variant"] != "tgat" or identity["dataset"] != args.dataset_name
            or identity["requested_seed"] != args.seed or args.seed != 0
            or args.device != "cpu" or controlled.policy != "nonhistorical"
            or not source.name.startswith("local-full-A-")):
        raise ValueError("Expected local TGAT condition A, seed 0")
    receipt = json.loads((source / "sampling.json").read_text())
    if receipt["validation"] != controlled.validation:
        raise ValueError("Validation sample changed")
    trainer = source / "trainer"
    checkpoints = {int(p.stem.split("epoch")[-1]): p
                   for p in trainer.glob("run0_resume_epoch*.pkl")}
    if not checkpoints:
        raise ValueError("Missing resume checkpoint")
    epoch = max(checkpoints)
    checkpoint = checkpoints[epoch]
    history = receipt["epochs"][:epoch + 1]
    if len(history) != epoch + 1 or not 0 <= epoch < args.num_epochs:
        raise ValueError("Invalid training history length")
    controlled.start(data, stop, epoch)
    meta = controlled.schedule.metadata
    for i, row in enumerate(history):
        if row["epoch"] != i or any(row[k] != meta[k] for k in (
                "seed", "policy_sha256", "stream_sha256", "mask_sha256", "eligible")):
            raise ValueError("Incompatible training schedule")
    if history[-1]["schedule_sha256"] != meta["schedule_sha256"]:
        raise ValueError("Negative draws differ from checkpoint")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state["epoch"] != epoch:
        raise ValueError("Checkpoint epoch mismatch")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    early = state["early_stopping"]
    stopping.best_epoch = early["best_epoch"]
    stopping.best_metrics = early["best_metrics"]
    stopping.counter = early["counter"]
    if stopping.best_epoch:
        # The latest best file may already reflect a later validation pass.
        best = trainer / f"run0_resume_epoch{stopping.best_epoch - 1}.pkl"
        if best.exists():
            weights = torch.load(best, map_location="cpu", weights_only=False)["model"]
        else:
            weights = torch.load(trainer / Path(stopping.save_model_path).name,
                                 map_location="cpu", weights_only=False)["model"]
        torch.save({"model": weights, "args": vars(args)}, stopping.save_model_path)
    rng = state.get("cpu_rng")
    if rng is not None:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
    else:
        # Avoid repeating epoch one's dropout stream after a legacy restart.
        seed = 1000000 + epoch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    controlled.epochs = history
    controlled.recovery = {
        "parent": str(source), "checkpoint": checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "trained_epochs": epoch + 1, "best_epoch_before_validation": stopping.best_epoch,
        "rng_restored": rng is not None, "fallback_seed": None if rng else seed,
        "parent_recovery": receipt.get("recovery"),
    }
    controlled.write_receipt()
    print("Recovered before validation:", controlled.recovery, flush=True)
    return epoch


class StageTimer:
    """Diagnostic only. Synchronize at stage boundaries to include CUDA work."""
    def __init__(self, device):
        import time
        import torch
        self.clock = time.perf_counter
        self.sync = (lambda: torch.cuda.synchronize(device)) if str(device).startswith("cuda") else lambda: None
        self.totals = {}
        self.sync()
        self.last = self.clock()

    def mark(self, stage):
        self.sync()
        now = self.clock()
        self.totals[stage] = self.totals.get(stage, 0.) + now - self.last
        self.last = now

    def report(self, steps):
        times = " ".join(f"{name}={seconds:.3f}s" for name, seconds in self.totals.items())
        print(f"[profile] steps={steps} {times}", flush=True)


def prune_resume_checkpoints(directory, prefix, epoch):
    """Only rotate this run's numbered snapshots after a successful save."""
    stem = f"{prefix}_resume_epoch"
    snapshots = []
    for path in Path(directory).iterdir():
        number = path.stem[len(stem):]
        if (path.name.startswith(stem) and path.suffix == ".pkl"
                and number.isdecimal() and int(number) <= epoch and path.is_file()):
            snapshots.append((int(number), path))
    for _, path in sorted(snapshots)[:-2]:
        path.unlink()
