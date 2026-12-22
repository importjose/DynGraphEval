"""
HPC evaluation script for DynGraphEval (no Modal dependency).

Runs Standard MRR + Recency MRR for a trained checkpoint directly on the
HPC node. Results are saved to results/{model}_{dataset}_{timestamp}.json.

Usage:
    python hpc/eval.py --model tgn --dataset tgbl-wiki --seed 0
    python hpc/eval.py --model edgebank --dataset tgbl-wiki
    python hpc/eval.py --model tgn --checkpoint data/checkpoints/tgn/tgbl-wiki/run0.pkl

Run from the DynGraphEval repo root.
"""

import argparse
from pathlib import Path
import json
import os
import sys
import datetime
import time
import hashlib
import importlib.metadata

# Ensure repo root is on sys.path
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="DynGraphEval — HPC evaluation")
    p.add_argument("--model",          default="tgn",
                   choices=["tgn", "tgn_fixed_enc", "tgn_constant_input", "tgn_no_enc",
                            "tgn_time_hour", "tgn_time_day", "tgn_time_week", "tgn_time_month",
                            "tgn_bin_hour", "tgn_bin_day", "tgn_bin_week", "tgn_bin_month",
                            "tgat", "tgat_fixed_enc", "tgat_constant_input", "tgat_no_enc",
                            "tgat_time_hour", "tgat_time_day", "tgat_time_week", "tgat_time_month",
                            "tgat_bin_hour", "tgat_bin_day", "tgat_bin_week", "tgat_bin_month",
                            "graphmixer", "graphmixer_constant_input", "graphmixer_no_enc",
                            "graphmixer_multiscale",
                            "graphmixer_time_hour", "graphmixer_time_day",
                            "graphmixer_time_week", "graphmixer_time_month",
                            "graphmixer_bin_hour", "graphmixer_bin_day",
                            "graphmixer_bin_week", "graphmixer_bin_month",
                            "tpnet", "edgebank"],
                   help="Model to evaluate")
    p.add_argument("--checkpoint",     default=None,
                   help="Explicit path to .pkl checkpoint. "
                        "Defaults to {checkpoints_dir}/{model}/{dataset}/run{seed}.pkl")
    p.add_argument("--dataset",        default="tgbl-wiki")
    p.add_argument("--seed",           type=int, default=0)
    p.add_argument("--num_neg",        type=int, default=999,
                   help="Negatives per edge for both metrics")
    p.add_argument("--skip_standard",  action="store_true",
                   help="Skip Standard MRR (reuse --standard_mrr value)")
    p.add_argument("--standard_mrr",   type=float, default=None,
                   help="Pre-computed Standard MRR (used with --skip_standard)")
    p.add_argument("--datasets_dir",    default=None,
                   help="TGB datasets directory. Default: data/datasets relative to repo root")
    p.add_argument("--checkpoints_dir", default=None,
                   help="Root checkpoints directory. Checkpoint resolved as "
                        "{checkpoints_dir}/{model}/{dataset}/run{seed}.pkl. "
                        "Default: data/checkpoints relative to repo root")
    p.add_argument("--output",         default=None,
                   help="Exact output JSON path (e.g. runs/<dataset>/<variant>/seed0/<run-id>/metrics.json). "
                        "Overrides --results_dir; legacy flat-file output remains the default.")
    p.add_argument("--results_dir",    default=None,
                   help="Output directory for JSON results. Default: results/ in repo root")
    p.add_argument("--neg_cache_dir",  default=None,
                   help="Directory to cache recency negatives. Default: neg_cache/ in DATA_DIR")
    p.add_argument("--max_test_events", type=int, default=None,
                   help="Smoke-test only: evaluate the first N timestamp-sorted test events")
    p.add_argument("--max_train_events", type=int, default=None,
                   help="Smoke-test only: use the first N training events for warmup/history")
    p.add_argument("--max_val_events", type=int, default=None,
                   help="Smoke-test only: use the first N validation events for warmup/history")
    p.add_argument("--score-cache", type=Path, help="Durable TGAT score database")
    p.add_argument("--quick-test", action="store_true", help="Exploratory 5% TGAT query sample")
    p.add_argument("--standalone", action="store_true", help="Leave training manifest unchanged")
    return p.parse_args()


def main():
    args = parse_args()

    datasets_dir    = args.datasets_dir    or os.path.join(REPO_DIR, "data", "datasets")
    checkpoints_dir = args.checkpoints_dir or os.path.join(REPO_DIR, "data", "checkpoints")
    results_dir     = args.results_dir     or os.path.join(REPO_DIR, "results")
    neg_cache_dir   = args.neg_cache_dir   or os.path.join(REPO_DIR, "neg_cache")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(neg_cache_dir, exist_ok=True)

    # ── Resolve checkpoint ─────────────────────────────────────────────────────
    checkpoint = args.checkpoint
    if checkpoint is None and args.model != "edgebank":
        checkpoint = os.path.join(
            checkpoints_dir, args.model, args.dataset, f"run{args.seed}.pkl",
        )
        _log(f"Checkpoint: {checkpoint}")
        if not os.path.exists(checkpoint):
            ckpt_dir = os.path.dirname(checkpoint)
            available = os.listdir(ckpt_dir) if os.path.isdir(ckpt_dir) else "directory does not exist"
            _log(f"ERROR: checkpoint not found at {checkpoint}")
            _log(f"  Available in {ckpt_dir}: {available}")
            sys.exit(1)

    import torch
    if args.model in ("tgat", "tgat_no_enc") and os.environ.get("TGAT_DEVICE"):
        from src.TGB_TPNet.utils.tgat_device import tgat_device
        device = torch.device(tgat_device(torch))
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"Device: {device}")

    # Apply the same transformation during memory warmup and link scoring.
    _TIME_GRAN_WIDTHS = {"hour": 3600, "day": 86400,
                         "week": 604800, "month": 2592000}

    def _apply_time_encoding_patch(model_name: str) -> None:
        if model_name in ("tgn_no_enc", "tgat_no_enc", "graphmixer_no_enc"):
            from models.tgn.tpnet_components import TimeEncoder

            def _zero_forward(self, timestamps):
                return torch.zeros(
                    timestamps.shape[0], timestamps.shape[1], self.time_dim,
                    device=timestamps.device, dtype=timestamps.dtype,
                )

            TimeEncoder.forward = _zero_forward
            _log("[no-encoding] TimeEncoder output forced to zero for warmup and scoring")
            return

        if model_name in ("tgn_constant_input", "tgat_constant_input", "graphmixer_constant_input"):
            from models.tgn.tpnet_components import TimeEncoder

            def _constant_input_forward(self, timestamps):
                constant = (1.0 + self.w.bias).view(1, 1, -1)
                return constant.expand(*timestamps.shape, self.time_dim).clone()

            TimeEncoder.forward = _constant_input_forward
            _log("[constant-input] TimeEncoder learned constant = 1 + bias for warmup and scoring")
            return

        for gran, width in _TIME_GRAN_WIDTHS.items():
            mode = ("binned" if model_name.endswith(f"_bin_{gran}") else
                    "scaled" if model_name.endswith(f"_time_{gran}") else None)
            if mode is None:
                continue
            from models.tgn.tpnet_components import TimeEncoder
            _orig = TimeEncoder.forward
            def _forward(self, timestamps, _w=width, _mode=mode, _orig=_orig):
                ages = (torch.floor(timestamps / _w) if _mode == "binned"
                        else timestamps / _w)
                return _orig(self, ages)
            TimeEncoder.forward = _forward
            _log(f"[time-{mode}] TimeEncoder input: "
                 f"{'floor(age / width)' if mode == 'binned' else 'age / width'} "
                 f"(width={width} input units)")
            return

    _apply_time_encoding_patch(args.model)

    # ── Load dataset ───────────────────────────────────────────────────────────
    _log(f"Loading dataset {args.dataset}...")
    from src.TGB_TPNet.utils.tgb_paths import tgb_root
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
    dataset_obj = PyGLinkPropPredDataset(name=args.dataset, root=tgb_root(datasets_dir))
    data       = dataset_obj.get_TemporalData()
    if args.dataset == "tgbl-uci":
        # Match training. The CSV idx column must never enter the model.
        data.msg = torch.zeros((len(data), 1), dtype=torch.float32)
    review_roles = args.dataset == "tgbl-review" and args.model in ("tgat", "tgat_no_enc")
    if review_roles:
        from src.TGB_TPNet.utils.review_roles import ReviewEvaluation
        dataset_obj = ReviewEvaluation(dataset_obj, data)
        data.dst = data.dst + dataset_obj.offset
        _log(f"Review product offset {dataset_obj.offset}")
    train_data = data[dataset_obj.train_mask]
    val_data   = data[dataset_obj.val_mask]
    test_data  = data[dataset_obj.test_mask]
    from src.TGB_TPNet.utils.DataLoader import complete_timestamp_prefix_length
    for name, limit in (("train", args.max_train_events), ("validation", args.max_val_events)):
        if limit is not None and limit <= 0:
            raise ValueError(f"--max_{'val' if name == 'validation' else name}_events must be positive")
    if args.max_test_events is not None and args.max_test_events <= 0:
        raise ValueError("--max_test_events must be positive")
    requested_counts = {
        "train": args.max_train_events,
        "validation": args.max_val_events,
        "test": args.max_test_events,
    }
    train_n = complete_timestamp_prefix_length(train_data.t.cpu().numpy(), args.max_train_events)
    val_n = complete_timestamp_prefix_length(val_data.t.cpu().numpy(), args.max_val_events)
    test_n = complete_timestamp_prefix_length(test_data.t.cpu().numpy(), args.max_test_events)
    train_data, val_data, test_data = train_data[:train_n], val_data[:val_n], test_data[:test_n]
    actual_counts = {"train": train_n, "validation": val_n, "test": test_n}
    if any(value is not None for value in requested_counts.values()):
        _log(f"SMOKE MODE prefixes: requested={requested_counts}, actual={actual_counts}")
    num_nodes  = int(max(data.src.max(), data.dst.max())) + 1
    msg_dim    = data.msg.shape[1]
    from scripts.provenance import capture_source, fingerprint_temporal_data, runtime_environment
    dataset_identity = fingerprint_temporal_data(
        ("train", train_data), ("validation", val_data), ("test", test_data),
        dataset_name=args.dataset)
    try:
        dataset_identity["py_tgb_version"] = importlib.metadata.version("py-tgb")
    except importlib.metadata.PackageNotFoundError:
        dataset_identity["py_tgb_version"] = None
    if review_roles:
        dataset_identity["product_offset"] = dataset_obj.offset
    _log(f"Dataset loaded: {len(data)} edges, {num_nodes} nodes, msg_dim={msg_dim}")

    # ── Instantiate model ──────────────────────────────────────────────────────
    from models.tgn.model                       import TPNetTGN
    from models.graphmixer.model                import GraphMixerModel
    from models.graphmixer_multiscale.model     import MultiScaleGraphMixerModel
    from models.tgat.model                      import TGATModel
    from models.tpnet.model                     import TPNetModel
    from models.edgebank.model                  import EdgeBankModel

    _log(f"Loading model {args.model}...")
    if (args.model in ("tgn", "tgn_fixed_enc", "tgn_constant_input", "tgn_no_enc") or
            args.model.startswith(("tgn_time_", "tgn_bin_"))):
        m = TPNetTGN(
            checkpoint_path=checkpoint,
            num_nodes=num_nodes,
            msg_dim=msg_dim,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
        )
        m.load_checkpoint()
    elif (args.model in ("tgat", "tgat_fixed_enc", "tgat_constant_input", "tgat_no_enc") or
            args.model.startswith(("tgat_time_", "tgat_bin_"))):
        m = TGATModel(
            checkpoint_path=checkpoint,
            num_nodes=num_nodes,
            msg_dim=msg_dim,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
        )
        m.load_checkpoint()
    elif args.model in ("graphmixer", "graphmixer_constant_input", "graphmixer_no_enc") or args.model.startswith(("graphmixer_time_", "graphmixer_bin_")):
        m = GraphMixerModel(
            checkpoint_path=checkpoint,
            num_nodes=num_nodes,
            msg_dim=msg_dim,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
        )
        m.load_checkpoint()
    elif args.model == "graphmixer_multiscale":
        m = MultiScaleGraphMixerModel(
            checkpoint_path=checkpoint,
            num_nodes=num_nodes,
            msg_dim=msg_dim,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
        )
        m.load_checkpoint()
    elif args.model == "tpnet":
        m = TPNetModel(
            checkpoint_path=checkpoint,
            num_nodes=num_nodes,
            msg_dim=msg_dim,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
        )
        m.load_checkpoint()
    elif args.model == "edgebank":
        m = EdgeBankModel()
        m.load_checkpoint()
    else:
        _log(f"Unknown model: {args.model}")
        sys.exit(1)

    # ── Run evaluation ─────────────────────────────────────────────────────────
    from evaluate.evaluator import Evaluator
    from evaluate.score_cache import ScoreCache, quick_indices
    from scripts.provenance import sha256_file

    queries = None
    cache = None
    if isinstance(m, TGATModel):
        _log(f"TGAT scoring: {m.scoring_mode}")
    if args.quick_test or args.score_cache:
        if args.model not in ("tgat", "tgat_no_enc") or any(requested_counts.values()):
            raise ValueError("Saved scores require uncapped TGAT history")
        if args.quick_test:
            if not args.standalone:
                raise ValueError("Quick tests must use a separate output")
            queries = quick_indices(test_data.t.cpu().numpy())
            _log(f"EXPLORATORY sample: {len(queries)} queries with full history")
        if args.score_cache:
            features = hashlib.sha256()
            for part in (train_data, val_data, test_data):
                features.update(part.msg.contiguous().numpy().tobytes())
            identity = {
                "weights": sha256_file(Path(checkpoint)), "model": args.model,
                "stream": dataset_identity["processed_fingerprint"],
                "features": features.hexdigest(), "device": str(device), "torch": torch.__version__,
                "code": {name: sha256_file(Path(REPO_DIR) / name) for name in (
                    "models/tgat/model.py", "models/tgat/tgat_components.py",
                    "models/tgn/tpnet_components.py", "hpc/eval.py", "evaluate/score_cache.py")},
            }
            identity["scoring_mode"] = m.scoring_mode
            identity["code"]["src/TGB_TPNet/utils/tgat_scoring.py"] = sha256_file(
                Path(REPO_DIR) / "src/TGB_TPNet/utils/tgat_scoring.py")
            if review_roles:
                identity["code"]["review_roles"] = sha256_file(
                    Path(REPO_DIR) / "src/TGB_TPNet/utils/review_roles.py")
            cache = ScoreCache(args.score_cache, identity)
            m.score_cache = cache
    ev = Evaluator(
        query_indices=queries,
        dataset=dataset_obj,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        dataset_name=args.dataset,
        neg_cache_dir=neg_cache_dir,
        num_neg=args.num_neg,
        seed=args.seed,
    )

    results = ev.run(
        model=m,
        model_name=args.model,
        skip_standard=args.skip_standard,
        standard_mrr=args.standard_mrr,
    )
    if cache:
        cache.close()
        results["score_cache"] = {"reused": cache.hits, "computed": cache.writes}
    if isinstance(m, TGATModel):
        results["tgat_scoring"] = m.scoring_mode
        results["test_device"] = str(device)
    if args.standalone:
        results["test_scope"] = "exploratory_stratified5" if args.quick_test else "full"
    results["model"]   = args.model
    results["dataset"] = args.dataset
    results["seed"]    = args.seed
    results["requested_seed"] = args.seed
    training_manifest_path = (os.path.join(os.path.dirname(os.path.abspath(checkpoint)),
                                           "manifest.json") if checkpoint else None)
    training_manifest = None
    if args.standalone and training_manifest_path:
        training_manifest_path = str(Path(training_manifest_path).with_name("training_manifest.json"))
    if training_manifest_path and os.path.isfile(training_manifest_path):
        with open(training_manifest_path) as manifest_file:
            training_manifest = json.load(manifest_file)
    results["actual_seed"] = (
        training_manifest.get("identity", {}).get("actual_seed")
        if training_manifest else None
    )
    results["code"] = capture_source()
    results["environment"] = runtime_environment()
    results["dataset_identity"] = dataset_identity
    results["evaluator_config"] = {
        "num_neg": args.num_neg,
        "recency_protocols": ["frozen", "online"],
        "strict_past": True,
        "equal_timestamp_visibility": "grouped_not_visible",
        "tgn_state_update": ("canonical_timestamp_group_batches"
                             if args.model.startswith("tgn") else "stateless"),
        "tgn_target_events_per_batch": (200 if args.model.startswith("tgn") else None),
        "standard_skipped": args.skip_standard,
        "requested_event_limits": requested_counts,
        "actual_event_counts": actual_counts,
    }
    results["job_id"] = os.environ.get("SLURM_JOB_ID")
    results["checkpoint_path"] = os.path.abspath(checkpoint) if checkpoint else None
    if checkpoint:
        digest = hashlib.sha256()
        with open(checkpoint, "rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(chunk)
        results["checkpoint_sha256"] = digest.hexdigest()
        if training_manifest:
            identity = training_manifest.get("identity", {})
            for field, expected in (("dataset", args.dataset), ("variant", args.model),
                                    ("requested_seed", args.seed)):
                observed = identity.get(field)
                if observed is not None and observed != expected:
                    raise ValueError(
                        f"Training manifest {field} mismatch: {observed!r} != {expected!r}")
            checkpoint_meta = (training_manifest.get("checkpoint") or
                               training_manifest.get("artifacts", {}).get("checkpoint"))
            if checkpoint_meta and checkpoint_meta.get("sha256") != results["checkpoint_sha256"]:
                raise ValueError("Checkpoint hash does not match training manifest")
    else:
        results["checkpoint_sha256"] = None
    results["encoding_mode"] = (
        "binned" if "_bin_" in args.model else
        "scaled" if "_time_" in args.model else
        "constant_input" if args.model.endswith("_constant_input") else
        "zero_output" if args.model.endswith("_no_enc") else
        "fixed_initialization" if args.model.endswith("_fixed_enc") else
        "native_fixed" if args.model == "graphmixer" else
        "learned_continuous"
    )
    results["bin_width"] = next(
        (width for gran, width in _TIME_GRAN_WIDTHS.items()
         if args.model.endswith((f"_bin_{gran}", f"_time_{gran}"))), None)
    results["time_scale"] = (1.0 / results["bin_width"]
                             if results["encoding_mode"] == "scaled" else None)
    results["constant_parameterization"] = (
        "one_plus_time_encoder_bias" if results["encoding_mode"] == "constant_input" else None)

    if training_manifest and "sampling" in training_manifest:
        results["checkpoint_validation"] = training_manifest["sampling"].get("validation")
        results["training_negative_policy"] = training_manifest["sampling"]["policy"]
        results["training_mask_sha256"] = training_manifest["sampling"]["mask_sha256"]

    # ── Save results ───────────────────────────────────────────────────────────
    ts    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{args.model}_{args.dataset}_{ts}.json"
    out   = os.path.abspath(args.output or os.path.join(results_dir, fname))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    results["run_id"] = os.path.basename(os.path.dirname(out)) if args.output else None

    per_event_path = os.path.splitext(out)[0] + ".per_event.jsonl"
    per_event_count = 0
    per_event_digest = hashlib.sha256()
    with open(per_event_path, "wb") as per_event_file:
        for protocol_key in ("recency_frozen", "recency_online"):
            for event in results[protocol_key].pop("_per_event"):
                line = (json.dumps(event, sort_keys=True) + "\n").encode()
                per_event_file.write(line)
                per_event_digest.update(line)
                per_event_count += 1
    results["per_event_artifact"] = {
        "path": per_event_path,
        "sha256": per_event_digest.hexdigest(),
        "n_records": per_event_count,
        "format": "jsonl",
    }

    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    if training_manifest is not None and not args.standalone:
        metrics_digest = hashlib.sha256()
        with open(out, "rb") as metrics_file:
            for chunk in iter(lambda: metrics_file.read(1024 * 1024), b""):
                metrics_digest.update(chunk)
        training_manifest["dataset_identity"] = dataset_identity
        training_manifest["evaluation"] = results["evaluator_config"]
        training_manifest["intervention"] = {
            "encoding_mode": results["encoding_mode"],
            "bin_width": results["bin_width"],
            "time_scale": results["time_scale"],
            "constant_parameterization": results["constant_parameterization"],
        }
        core_variants = {
            "tgn", "tgn_fixed_enc", "tgn_constant_input", "tgn_no_enc",
            "tgat", "tgat_fixed_enc", "tgat_constant_input", "tgat_no_enc",
            "graphmixer", "graphmixer_constant_input", "graphmixer_no_enc",
        }
        is_confirmatory = (args.model in core_variants or
                            args.model.startswith(("tgn_bin_", "tgat_bin_", "graphmixer_bin_")))
        if is_confirmatory:
            training_manifest["training_protocol"] = {
                "batch_construction": "canonical_timestamp_group_batches",
                "training_target_events_per_batch": 200,
                "validation_target_events_per_batch": (
                    200 if args.dataset == "tgbl-comment" and args.model in ("tgat", "tgat_no_enc")
                    else 2),
                "validation_reduction": "event_weighted_mean",
                "equal_timestamp_groups_split": False,
                "persistent_memory": args.model.startswith("tgn"),
                "within_batch_memory_visibility": (
                    "pre_batch_state_only" if args.model.startswith("tgn") else "not_applicable"),
                "message_order": (
                    "global_event_row_source_then_destination"
                    if args.model.startswith("tgn") else "not_applicable"),
                "warmup_mode": "eval",
            }
        else:
            training_manifest["training_protocol"] = {
                "batch_construction": "variant_specific_not_confirmatory",
            }
        training_manifest.setdefault("artifacts", {})["metrics"] = {
            "path": out, "byte_size": os.path.getsize(out),
            "sha256": metrics_digest.hexdigest(),
        }
        training_manifest["artifacts"]["per_event"] = results["per_event_artifact"]
        training_receipt = os.path.join(os.path.dirname(training_manifest_path),
                                        "training_manifest.json")
        if os.path.isfile(training_receipt):
            with open(training_receipt, "rb") as receipt_file:
                receipt_sha256 = hashlib.sha256(receipt_file.read()).hexdigest()
            training_manifest["artifacts"]["training_manifest"] = {
                "path": training_receipt,
                "byte_size": os.path.getsize(training_receipt),
                "sha256": receipt_sha256,
            }
        with open(training_manifest_path, "w") as manifest_file:
            json.dump(training_manifest, manifest_file, indent=2, sort_keys=True)

    _log(f"Results saved to: {out}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
