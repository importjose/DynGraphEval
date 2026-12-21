"""Validate Phase 1 smoke attempts and optionally promote valid local manifests."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

CORE_VARIANTS = {
    "tgn", "tgn_fixed_enc", "tgn_constant_input", "tgn_no_enc",
    "tgat", "tgat_fixed_enc", "tgat_constant_input", "tgat_no_enc",
    "graphmixer", "graphmixer_constant_input", "graphmixer_no_enc",
}
EXPECTED_MODES = {
    "tgn": "learned_continuous",
    "tgn_fixed_enc": "fixed_initialization",
    "tgn_constant_input": "constant_input",
    "tgn_no_enc": "zero_output",
    "tgat": "learned_continuous",
    "tgat_fixed_enc": "fixed_initialization",
    "tgat_constant_input": "constant_input",
    "tgat_no_enc": "zero_output",
    "graphmixer": "native_fixed",
    "graphmixer_constant_input": "constant_input",
    "graphmixer_no_enc": "zero_output",
}
ERROR_MARKERS = ("traceback", "out of memory", "time limit", "cancelled", "error:")


def load(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message, directory):
    raise SystemExit(f"{message}: {directory}")


def validate_attempt(directory, expected_test_events, expected_limit,
                     expected_train_limit, expected_val_limit):
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    metrics_path = directory / "metrics.json"
    per_event_path = directory / "metrics.per_event.jsonl"
    training_manifest_path = directory / "training_manifest.json"
    log_path = directory / "run.log"
    for path in (manifest_path, metrics_path, per_event_path,
                 training_manifest_path, log_path):
        if not path.is_file():
            fail(f"Missing {path.name}", directory)

    manifest, metrics = load(manifest_path), load(metrics_path)
    identity = manifest["identity"]
    variant = identity["variant"]
    if manifest.get("status") != "succeeded":
        fail("Attempt did not succeed", directory)
    if identity["requested_seed"] != identity["actual_seed"]:
        fail("Seed mismatch", directory)
    if metrics["actual_seed"] != identity["actual_seed"]:
        fail("Metrics seed mismatch", directory)
    if metrics["checkpoint_sha256"] != manifest["artifacts"]["checkpoint"]["sha256"]:
        fail("Checkpoint hash mismatch", directory)
    if metrics.get("code") != manifest.get("code"):
        fail("Metrics/source provenance mismatch", directory)

    evaluator_config = metrics["evaluator_config"]
    if evaluator_config.get("standard_skipped"):
        fail("Standard evaluation was skipped", directory)
    requested = evaluator_config.get("requested_event_limits", {})
    actual = evaluator_config.get("actual_event_counts", {})
    expected_requested = {
        "test": expected_limit,
        "train": expected_train_limit,
        "validation": expected_val_limit,
    }
    if requested != expected_requested:
        fail(f"Unexpected requested event limits {requested!r}", directory)
    for split, limit in expected_requested.items():
        count = actual.get(split)
        if not isinstance(count, int) or count < 0:
            fail(f"Missing actual {split} event count", directory)
        if limit is not None and count < limit:
            fail(f"Actual {split} prefix is shorter than requested", directory)
    if not evaluator_config.get("strict_past"):
        fail("Strict-past policy disabled", directory)
    if evaluator_config.get("equal_timestamp_visibility") != "grouped_not_visible":
        fail("Equal-time policy mismatch", directory)

    dataset = metrics["dataset_identity"]
    if dataset.get("timestamp_unit_verification") != "verified":
        fail("Timestamp unit is not verified", directory)
    if dataset.get("timestamp_unit") != "seconds" or dataset.get("timestamp_origin") != "relative_observation_start":
        fail("tgbl-wiki timestamp semantics mismatch", directory)

    expected_mode = EXPECTED_MODES.get(variant)
    if expected_mode and metrics.get("encoding_mode") != expected_mode:
        fail(f"Encoding mode {metrics.get('encoding_mode')!r} != {expected_mode!r}", directory)
    if manifest.get("intervention", {}).get("encoding_mode") != metrics.get("encoding_mode"):
        fail("Manifest intervention metadata mismatch", directory)
    if expected_mode == "constant_input":
        parameterization = "one_plus_time_encoder_bias"
        if metrics.get("constant_parameterization") != parameterization:
            fail("C2 parameterization metadata missing", directory)
        if manifest.get("intervention", {}).get("constant_parameterization") != parameterization:
            fail("Manifest C2 parameterization mismatch", directory)
    training_protocol = manifest.get("training_protocol", {})
    if training_protocol.get("batch_construction") != "canonical_timestamp_group_batches":
        fail("Canonical-batch protocol missing", directory)
    if training_protocol.get("training_target_events_per_batch") != 200:
        fail("Canonical training batch target mismatch", directory)
    if training_protocol.get("equal_timestamp_groups_split") is not False:
        fail("Protocol permits split equal-time groups", directory)
    if training_protocol.get("persistent_memory") != variant.startswith("tgn"):
        fail("Persistent-memory protocol metadata mismatch", directory)

    n_test = None
    cache_hashes = {}
    for policy in ("frozen", "online"):
        result = metrics[f"recency_{policy}"]
        coverage = result["coverage"]
        if coverage["n_test"] != coverage["n_eligible"] + coverage["n_excluded"]:
            fail(f"Coverage mismatch ({policy})", directory)
        if coverage["n_test"] != actual["test"]:
            fail(f"Unexpected n_test ({policy})", directory)
        if expected_test_events is not None and coverage["n_test"] < expected_test_events:
            fail(f"Test prefix shorter than requested ({policy})", directory)
        if result["history_policy"] != policy or not result["strict_past"]:
            fail(f"Protocol metadata mismatch ({policy})", directory)
        n_test = coverage["n_test"]
        cache_hashes[policy] = result["candidate_set"]["cache_sha256"]

    per_meta = metrics["per_event_artifact"]
    if per_meta["n_records"] != 2 * n_test:
        fail("Per-event metadata count mismatch", directory)
    if sha256(per_event_path) != per_meta["sha256"]:
        fail("Per-event hash mismatch", directory)
    if manifest["artifacts"]["per_event"]["sha256"] != per_meta["sha256"]:
        fail("Manifest per-event hash mismatch", directory)
    if sha256(metrics_path) != manifest["artifacts"]["metrics"]["sha256"]:
        fail("Manifest metrics hash mismatch", directory)
    training_receipt = manifest["artifacts"].get("training_manifest", {})
    if sha256(training_manifest_path) != training_receipt.get("sha256"):
        fail("Immutable training-manifest hash mismatch", directory)

    counts = Counter()
    event_indices = defaultdict(set)
    with per_event_path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            record = json.loads(line)
            policy = record.get("history_policy")
            if policy not in ("frozen", "online"):
                fail(f"Unknown per-event policy on line {line_number}", directory)
            counts[policy] += 1
            event_indices[policy].add(record["event_index"])
            candidate_blob = json.dumps(
                record["candidate_ids"], separators=(",", ":")).encode()
            if hashlib.sha256(candidate_blob).hexdigest() != record["candidate_sha256"]:
                fail(f"Candidate hash mismatch on line {line_number}", directory)
            if record["candidate_count"] != len(record["candidate_ids"]):
                fail(f"Candidate count mismatch on line {line_number}", directory)
    for policy in ("frozen", "online"):
        if counts[policy] != n_test or event_indices[policy] != set(range(n_test)):
            fail(f"Incomplete per-event records ({policy})", directory)

    raw_log = log_path.read_text(errors="replace")
    if expected_train_limit is not None and expected_val_limit is not None:
        count_patterns = {
            "train": r"Train edges:\s+([\d,]+) actual \(([\d,]+) requested\)",
            "validation": r"Val edges:\s+([\d,]+) actual \(([\d,]+) requested\)",
        }
        expected_requests = {
            "train": expected_train_limit,
            "validation": expected_val_limit,
        }
        for split, pattern in count_patterns.items():
            matches = re.findall(pattern, raw_log)
            if not matches:
                fail(f"Trainer {split} prefix log missing", directory)
            logged_actual, logged_requested = (
                int(value.replace(",", "")) for value in matches[-1])
            if logged_requested != expected_requests[split]:
                fail(f"Trainer {split} requested count mismatch", directory)
            if logged_actual != actual[split]:
                fail(f"Trainer/evaluator {split} prefix mismatch", directory)

    log = raw_log.lower()
    if any(marker in log for marker in ERROR_MARKERS):
        fail("Error marker found in log", directory)
    marker = {
        "zero_output": "timeencoder output zeroed",
        "constant_input": "learned constant = 1 + bias",
        "fixed_initialization": "froze timeencoder",
    }.get(expected_mode)
    if marker and marker not in log:
        fail(f"Intervention log marker missing ({marker})", directory)

    return {
        "directory": str(directory), "variant": variant,
        "seed": identity["actual_seed"],
        "checkpoint_sha256": metrics["checkpoint_sha256"],
        "source_tree_sha256": manifest["code"]["source_tree_sha256"],
        "cache_hashes": cache_hashes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", help="Structured smoke run directories")
    parser.add_argument("--expected-test-events", type=int, default=500)
    parser.add_argument("--expected-train-limit", type=int, default=5000)
    parser.add_argument("--expected-val-limit", type=int, default=1000)
    parser.add_argument("--full", action="store_true",
                        help="Require untruncated train, validation, and test data")
    parser.add_argument("--require-core", action="store_true")
    parser.add_argument("--promote", action="store_true",
                        help="Mark validated local manifests valid and write validation.json")
    args = parser.parse_args()

    expected_limit = None if args.full else args.expected_test_events
    expected_train_limit = None if args.full else args.expected_train_limit
    expected_val_limit = None if args.full else args.expected_val_limit
    attempts = [validate_attempt(
        Path(d), None if args.full else args.expected_test_events, expected_limit,
        expected_train_limit, expected_val_limit)
        for d in args.run_dirs]
    if len({item["source_tree_sha256"] for item in attempts}) != 1:
        raise SystemExit("Smoke attempts used different source trees")
    for policy in ("frozen", "online"):
        hashes = {item["cache_hashes"][policy] for item in attempts}
        if len(hashes) != 1:
            raise SystemExit(f"Candidate cache mismatch ({policy})")

    by_variant = defaultdict(list)
    for item in attempts:
        by_variant[item["variant"]].append(item)
    for variant, runs in by_variant.items():
        if len({run["seed"] for run in runs}) > 1 and len({run["checkpoint_sha256"] for run in runs}) == 1:
            raise SystemExit(f"Different seeds produced one checkpoint hash: {variant}")
    seed_zero_hashes = [
        next(run["checkpoint_sha256"] for run in runs if run["seed"] == 0)
        for runs in by_variant.values() if any(run["seed"] == 0 for run in runs)
    ]
    if len(seed_zero_hashes) != len(set(seed_zero_hashes)):
        raise SystemExit("Different seed-0 variants reused a checkpoint")
    if args.require_core and set(by_variant) != CORE_VARIANTS:
        missing = sorted(CORE_VARIANTS - set(by_variant))
        extra = sorted(set(by_variant) - CORE_VARIANTS)
        raise SystemExit(f"Core matrix mismatch; missing={missing}, extra={extra}")

    if args.promote:
        for item in attempts:
            directory = Path(item["directory"])
            report = {
                "schema_version": 1,
                "validator": "scripts/verify_phase1_smoke.py",
                "status": "valid",
                "expected_test_events": args.expected_test_events,
            }
            (directory / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
            manifest_path = directory / "manifest.json"
            manifest = load(manifest_path)
            manifest["validity_status"] = "valid"
            manifest.setdefault("artifacts", {})["validation"] = {
                "path": str((directory / "validation.json").resolve()),
                "sha256": sha256(directory / "validation.json"),
            }
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    print(f"Validated {len(attempts)} Phase 1 smoke attempt(s).")


if __name__ == "__main__":
    main()
