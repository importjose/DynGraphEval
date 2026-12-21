"""Capture immutable source/run provenance for HPC attempts."""
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SIDECAR = ROOT / ".source-provenance.json"
_SOURCE_CACHE = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          check=True).stdout


def capture_source() -> dict:
    global _SOURCE_CACHE
    if _SOURCE_CACHE is not None:
        return dict(_SOURCE_CACHE)
    try:
        commit = _git("rev-parse", "HEAD").strip()
        branch = _git("rev-parse", "--abbrev-ref", "HEAD").strip()
        index_entries = {}
        for line in _git("ls-files", "-s").splitlines():
            metadata, relative = line.split("\t", 1)
            index_entries[relative] = metadata.split()[1]
        tracked = set(index_entries)
        untracked = set(_git("ls-files", "--others", "--exclude-standard").splitlines())
        modified = set(_git("diff", "--name-only", "HEAD").splitlines())
        excluded_prefixes = ("archive/", "data/", "docs/", "evidence/", "mlruns/",
                             "outputs/", "results/", "runs/")
        def include(relative):
            return (not relative.startswith(excluded_prefixes)
                    and not relative.endswith((".ipynb", ".pdf"))
                    and Path(relative).name != ".DS_Store")
        paths = sorted(relative for relative in tracked | untracked if include(relative))
        dirty_paths = sorted(relative for relative in modified | untracked if include(relative))
        dirty = bool(dirty_paths)
    except (OSError, subprocess.CalledProcessError):
        if SOURCE_SIDECAR.exists():
            _SOURCE_CACHE = json.loads(SOURCE_SIDECAR.read_text())
        else:
            _SOURCE_CACHE = {"git_commit": None, "branch": None, "dirty": None,
                             "diff_sha256": None, "source_tree_sha256": None}
        return dict(_SOURCE_CACHE)

    tree_digest = hashlib.sha256()
    dirty_path_set = set(dirty_paths)
    for relative in paths:
        path = ROOT / relative
        tree_digest.update(relative.encode() + b"\0")
        if relative in index_entries and relative not in dirty_path_set:
            # The Git object ID already identifies the exact unchanged bytes;
            # avoid forcing cloud-evicted working-tree files to download.
            tree_digest.update(index_entries[relative].encode())
        elif path.is_file():
            tree_digest.update(path.read_bytes())

    # Hash only dirty paths and their current content. This records the exact
    # working-tree state without constructing a potentially huge binary diff.
    diff_digest = hashlib.sha256()
    for relative in dirty_paths:
        path = ROOT / relative
        diff_digest.update(relative.encode() + b"\0")
        diff_digest.update(path.read_bytes() if path.is_file() else b"<deleted>")
    _SOURCE_CACHE = {
        "git_commit": commit,
        "branch": branch,
        "dirty": dirty,
        "diff_sha256": diff_digest.hexdigest(),
        "source_tree_sha256": tree_digest.hexdigest(),
    }
    return dict(_SOURCE_CACHE)


def fingerprint_temporal_data(*parts, dataset_name=None) -> dict:
    """Hash temporal split identity and summarize timestamp ranges/dtypes."""
    import numpy as np
    from evaluate.dataset_metadata import timestamp_metadata

    digest = hashlib.sha256()
    split_summaries = {}
    for name, part in parts:
        arrays = {
            "src": part.src.detach().cpu().numpy(),
            "dst": part.dst.detach().cpu().numpy(),
            "t": part.t.detach().cpu().numpy(),
        }
        split_digest = hashlib.sha256()
        for field, array in arrays.items():
            contiguous = np.ascontiguousarray(array)
            marker = str((field, contiguous.dtype.str, contiguous.shape)).encode()
            split_digest.update(marker)
            split_digest.update(contiguous.tobytes())
            digest.update(name.encode() + marker + contiguous.tobytes())
        times = arrays["t"]
        split_summaries[name] = {
            "count": int(len(times)),
            "timestamp_dtype": str(times.dtype),
            "timestamp_min": float(times.min()) if len(times) else None,
            "timestamp_max": float(times.max()) if len(times) else None,
            "sha256": split_digest.hexdigest(),
        }
    temporal_metadata = timestamp_metadata(dataset_name) if dataset_name else {
        "unit": "unknown", "origin": "unknown", "verification": "unverified"}
    return {
        "processed_fingerprint": digest.hexdigest(),
        "timestamp_unit": temporal_metadata["unit"],
        "timestamp_origin": temporal_metadata["origin"],
        "timestamp_unit_verification": temporal_metadata["verification"],
        "timestamp_evidence": temporal_metadata.get("evidence"),
        "splits": split_summaries,
    }


def runtime_environment() -> dict:
    lock = ROOT / "uv.lock"
    try:
        import torch
        torch_info = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        }
    except (ImportError, AttributeError):
        torch_info = {"torch": None, "cuda": None, "cudnn": None, "gpu": None}
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "uv_lock_sha256": sha256_file(lock) if lock.exists() else None,
        **torch_info,
    }


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def init_manifest(args):
    source = capture_source()
    payload = {
        "schema_version": 1,
        "experiment_id": f"{args.dataset}:{args.variant}:seed{args.seed}",
        "attempt_id": args.run_id,
        "status": "running",
        "validity_status": "unresolved",
        "identity": {
            "dataset": args.dataset,
            "variant": args.variant,
            "requested_seed": args.seed,
            "actual_seed": None,
        },
        "scheduler": {
            "backend": "slurm" if os.environ.get("SLURM_JOB_ID") else "local",
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "hostname": platform.node(),
        },
        "code": source,
        "environment": runtime_environment(),
        "config": {"argv": args.training_argv or None},
        "artifacts": {},
        "timestamps": {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat()},
    }
    write_json(Path(args.manifest), payload)


def fail_manifest(args):
    path = Path(args.manifest)
    if not path.is_file():
        return
    payload = json.loads(path.read_text())
    if payload.get("status") == "running":
        payload["status"] = "failed"
        payload["failure"] = {"exit_code": args.exit_code}
        payload["timestamps"]["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        write_json(path, payload)


def finalize_manifest(args):
    path = Path(args.manifest)
    payload = json.loads(path.read_text())
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    if os.environ.get("TGAT_NEGATIVE_POLICY"):
        receipt = path.with_name("sampling.json")
        sampling = json.loads(receipt.read_text())
        policy = os.environ["TGAT_NEGATIVE_POLICY"]
        expected = "nonhistorical_random" if policy == "nonhistorical" else policy
        if (sampling["policy"] != expected or sampling["seed"] != args.actual_seed
                or not sampling["epochs"]):
            raise ValueError("Training schedule does not match the requested run")
        payload["experiment_id"] += ":" + expected
        validation = sampling.get("validation")
        if validation:
            payload["experiment_id"] += ":" + validation["mode"]
            payload["identity"]["validation_mode"] = validation["mode"]
        payload["identity"]["negative_policy"] = expected
        payload["identity"]["training_device"] = os.environ.get("TGAT_DEVICE", "cuda")
        payload["identity"]["validation_device"] = os.environ.get(
            "TGAT_VALIDATION_DEVICE", payload["identity"]["training_device"])
        payload["identity"]["validation_scoring"] = os.environ.get("TGAT_SCORING", "joint")
        payload["sampling"] = sampling
        payload["artifacts"]["sampling"] = {
            "path": str(receipt.resolve()), "byte_size": receipt.stat().st_size,
            "sha256": sha256_file(receipt),
        }
    payload["status"] = "succeeded"
    payload["identity"]["actual_seed"] = args.actual_seed
    payload["artifacts"]["checkpoint"] = {
        "path": str(checkpoint.resolve()),
        "byte_size": checkpoint.stat().st_size,
        "sha256": sha256_file(checkpoint),
    }
    payload["timestamps"]["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    write_json(path, payload)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    source = sub.add_parser("source")
    source.add_argument("--output", default=str(SOURCE_SIDECAR))

    init = sub.add_parser("init")
    init.add_argument("--manifest", required=True)
    init.add_argument("--dataset", required=True)
    init.add_argument("--variant", required=True)
    init.add_argument("--seed", required=True, type=int)
    init.add_argument("--run-id", required=True)
    init.add_argument("--training-argv")

    failed = sub.add_parser("fail")
    failed.add_argument("--manifest", required=True)
    failed.add_argument("--exit-code", required=True, type=int)

    finalize = sub.add_parser("finalize")
    finalize.add_argument("--manifest", required=True)
    finalize.add_argument("--checkpoint", required=True)
    finalize.add_argument("--actual-seed", required=True, type=int)
    args = parser.parse_args()

    if args.command == "source":
        write_json(Path(args.output), capture_source())
    elif args.command == "init":
        init_manifest(args)
    elif args.command == "fail":
        fail_manifest(args)
    else:
        finalize_manifest(args)


if __name__ == "__main__":
    main()
