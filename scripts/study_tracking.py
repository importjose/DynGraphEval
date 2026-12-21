"""Check tracking connectivity and attach full evaluation scores to the trainer run."""
import os
from pathlib import Path
import sys
from urllib.parse import urlparse


def check(uri):
    if urlparse(uri).scheme not in ("http", "https"):
        raise SystemExit("Set MLFLOW_SERVER to the tracking server URL")
    os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "0"
    os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "5"
    from mlflow import MlflowClient
    try:
        MlflowClient(tracking_uri=uri).search_experiments(max_results=1)
    except Exception as exc:
        raise SystemExit(f"MLflow API unreachable ({type(exc).__name__}). No job started.") from exc
    print("MLflow tracking API connected.")


def log_scores(client, run_id, result):
    scores = {"test_standard_mrr": result["standard_mrr"]}
    for policy in ("online", "frozen"):
        for label in ("all", "explore", "return"):
            row = result[policy][label]
            scores[f"test_{policy}_{label}_mrr"] = row["recency_mrr"]
            scores[f"test_{policy}_{label}_eligible"] = row["n_eligible"]
    for key, value in scores.items():
        if value is not None:
            client.log_metric(run_id, key, float(value))
    client.set_tag(run_id, "test_checkpoint_sha256", result["checkpoint_sha256"])
    client.set_tag(run_id, "full_test", "verified")


if __name__ == "__main__":
    uri = os.environ["MLFLOW_TRACKING_URI"]
    if sys.argv[1:] == ["check"]:
        check(uri)
    elif len(sys.argv) == 4 and sys.argv[1] == "results":
        from study_results import summarize_full
        from mlflow import MlflowClient
        folder = Path(sys.argv[2])
        result = summarize_full(folder / "metrics.json", Path(sys.argv[3]))
        log_scores(MlflowClient(tracking_uri=uri), (folder / "mlflow_run_id").read_text().strip(), result)
    else:
        raise SystemExit("Expected check or results RUN_DIR DATASETS_DIR")
