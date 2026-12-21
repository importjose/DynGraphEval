"""Verify a full evaluation against the original stream and report strict novelty."""
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_recency_inactivity import annotate_stream, dataset_arrays, sha256_file
from scripts.analyze_recency_inactivity_scores import load_model_evidence, validate_join, summarize, GAPS


def summarize_full(path, datasets):
    from src.TGB_TPNet.utils.tgb_paths import tgb_root
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
    metrics = json.loads(path.read_text())
    if metrics.get("test_scope", "full") != "full" or any(
            metrics["evaluator_config"]["requested_event_limits"].values()):
        raise ValueError("Full results required")
    events = path.with_suffix(".per_event.jsonl")
    if sha256_file(events) != metrics["per_event_artifact"]["sha256"]:
        raise ValueError("Event artifact checksum mismatch")
    if sha256_file(Path(metrics["checkpoint_path"])) != metrics["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    dataset = PyGLinkPropPredDataset(name=metrics["dataset"], root=tgb_root(datasets))
    rows, _ = annotate_stream(*dataset_arrays(dataset))
    test = {r["split_event_index"]: r for r in rows if r["split"] == "test"}
    evidence = load_model_evidence(events)
    validate_join(test, {"run": evidence})
    result = {"checkpoint_sha256": metrics["checkpoint_sha256"],
              "standard_mrr": metrics["standard_mrr"], "n_test": len(test)}
    for policy in ("online", "frozen"):
        scored = [evidence[policy, i] for i in test]
        summary = summarize(scored)
        if round(summary["recency_mrr"], 4) != metrics["recency_" + policy]["mrr"]:
            raise ValueError("Recency MRR mismatch")
        if round(summary["standard_mrr"], 4) != metrics["standard_mrr"]:
            raise ValueError("Standard MRR mismatch")
        result[policy] = {"all": summary}
        for label in ("explore", "return"):
            subset = [i for i in test if test[i]["strict_online_stratum"] == label]
            result[policy][label] = summarize([evidence[policy, i] for i in subset])
            result[policy][label]["by_gap"] = {
                gap: summarize([evidence[policy, i] for i in subset if test[i]["source_gap_category"] == gap])
                for gap in GAPS}
    path.with_name("strict_novelty.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    result = summarize_full(Path(sys.argv[1]), Path(sys.argv[2]))
    for policy in ("online", "frozen"):
        for stratum in ("all", "explore", "return"):
            row = result[policy][stratum]
            print(policy, stratum, row["n_eligible"], row["n_total"], row["recency_mrr"], row["standard_mrr"])
    for gap, row in result["online"]["explore"]["by_gap"].items():
        print(gap, row["n_eligible"], row["recency_mrr"])
