"""Check full training support before submission or verify four completed smoke runs."""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def preflight(datasets_dir):
    import numpy as np
    from src.TGB_TPNet.utils.tgb_paths import tgb_root
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
    from scripts.analyze_recency_inactivity import annotate_stream, dataset_arrays

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
    from recency_sampling import build_schedule

    dataset = PyGLinkPropPredDataset(name="tgbl-wiki", root=tgb_root(datasets_dir))
    src, dst, times, splits = dataset_arrays(dataset)
    rows, audit = annotate_stream(src, dst, times, splits)
    train = splits == "train"
    reference = np.array([r["training_loss_eligible"] for r in rows if r["split"] == "train"])
    if (len(reference), reference.sum(), audit["train_eligible_distinct_sources"],
            audit["train_loss_by_novelty"]["explore"]["eligible"],
            audit["canonical_train_batches"]["zero_eligible_count"]) != (110232, 55992, 1935, 7021, 0):
        raise ValueError("Dataset support differs from the Phase 2 tgbl-wiki audit")
    for policy in ("historical", "nonhistorical"):
        # The TPNet loader reserves node ID zero for padding.
        schedule = build_schedule(src[train] + 1, dst[train] + 1, times[train], policy, 0)
        np.testing.assert_array_equal(schedule.mask, reference)
        print(policy, "55992/110232 retained, mask", schedule.metadata["mask_sha256"])


def verify(paths, require_current=False):
    pairs = {}
    common = None
    for path in paths:
        run = json.loads(path.read_text())
        identity, schedule = run["identity"], run["sampling"]
        policy = schedule["policy"]
        model = identity["variant"]
        if (run["status"] != "succeeded" or identity["dataset"] != "tgbl-wiki"
                or identity["negative_policy"] != policy
                or identity["actual_seed"] != 0 or schedule["seed"] != 0
                or policy not in ("historical", "nonhistorical_random")
                or model not in ("tgat", "tgat_no_enc") or len(schedule["epochs"]) != 1
                or not run["artifacts"]["per_event"]["n_records"]):
            raise ValueError(f"Invalid smoke run: {path}")
        if require_current:
            from scripts.provenance import capture_source, sha256_file
            digest = capture_source()["source_tree_sha256"]
            limits = {"train": 5000, "validation": 1000, "test": 500}
            if (not digest or run["code"]["source_tree_sha256"] != digest
                    or run["evaluation"]["requested_event_limits"] != limits
                    or run["scheduler"]["backend"] != "slurm"
                    or str(run["scheduler"]["job_id"]) != path.parent.name):
                raise ValueError(f"Expected a current Athene smoke run: {path}")
            for name in ("checkpoint", "sampling", "metrics", "per_event"):
                artifact = run["artifacts"][name]
                if sha256_file(Path(artifact["path"])) != artifact["sha256"]:
                    raise ValueError(f"Changed {name} artifact for {path}")
        epoch = schedule["epochs"][0]
        if not (epoch["optimizer_steps"] > 0 and epoch["retained_events"] == schedule["eligible"] > 0):
            raise ValueError(f"Missing updates or retained events: {path}")
        signature = (schedule.get("validation"), schedule["stream_sha256"], schedule["mask_sha256"], epoch["optimizer_steps"],
                     run["dataset_identity"]["processed_fingerprint"], run["evaluation"],
                     run["code"]["source_tree_sha256"])
        if common is not None and signature != common:
            raise ValueError("Unmatched training stream, mask, update count or evaluation dataset")
        common = signature
        family = pairs.setdefault(policy, {})
        family[model] = epoch["schedule_sha256"]
    if len(pairs) != 2 or any(len(pair) != 2 or len(set(pair.values())) != 1
                              for pair in pairs.values()):
        raise ValueError("Expected both encoder variants with paired schedules for each policy")
    print("All four smoke receipts match. Review metrics and logs before full training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--datasets-dir", type=Path)
    mode.add_argument("--manifests", type=Path, nargs=4)
    parser.add_argument("--require-current", action="store_true",
                        help="Require verified cluster artifacts from the current source tree")
    args = parser.parse_args()
    if args.datasets_dir:
        preflight(args.datasets_dir)
    else:
        verify(args.manifests, args.require_current)
