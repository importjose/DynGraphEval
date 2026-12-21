"""
Modal evaluation app for DynGraphEval.

Run from the DynGraphEval root directory:
    modal run deploy/modal/eval.py --model tgn
    modal run deploy/modal/eval.py --model tgn --checkpoint /data/checkpoints/tgn/tgbl-wiki/run0.pkl

Prints Standard MRR + Recency MRR results as JSON.
"""

import os
import sys
import json
import datetime
import time
import hashlib

import modal
import mlflow

# ── Image (same deps as train.py) ─────────────────────────────────────────────
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.4.0",
        "torchvision==0.19.0",
        "torch-geometric==2.6.1",
        "py-tgb>=2.2",
        "numpy>=2.0",
        "pandas>=2.0",
        "tqdm>=4.65",
        "pyyaml>=6.0",
        # Match train image exactly so py-tgb resolves to the same version
        "numba",
        "wandb",
        "scikit-learn",
        "scipy",
        "mlflow>=2.14",
    )
    .add_local_dir(".", remote_path="/repo", copy=True)
)

volume          = modal.Volume.from_name("dyngrapheval-data", create_if_missing=True)
VOLUME_PATH     = "/data"
DATASETS_DIR    = f"{VOLUME_PATH}/datasets"
CHECKPOINTS_DIR = f"{VOLUME_PATH}/checkpoints"

app = modal.App("dyngrapheval-eval")


def _flatten_results(results: dict) -> dict:
    """Flatten the nested eval results dict into scalar MLflow metrics."""
    flat = {
        "standard_mrr":         results.get("standard_mrr"),
        "standard_mrr_return":  results.get("standard_mrr_return"),
        "standard_mrr_explore": results.get("standard_mrr_explore"),
        "recency_mrr":          results.get("recency_mrr"),
        "n_scored":             results.get("n_scored"),
    }
    for k, v in results.get("recency_k_curve", {}).items():
        flat[f"recency_{k}"] = v
    for k, v in results.get("recency_return", {}).items():
        if k != "n":
            flat[f"recency_return_{k}"] = v
        else:
            flat["recency_return_n"] = v
    for k, v in results.get("recency_explore", {}).items():
        if k != "n":
            flat[f"recency_explore_{k}"] = v
        else:
            flat["recency_explore_n"] = v
    return {k: v for k, v in flat.items() if v is not None}


@app.function(
    image=image,
    gpu="T4",           # eval needs less VRAM than training
    timeout=14400,      # 4 hours: warmup×2 (~5min each) + scoring×2 (~35min each)
    volumes={VOLUME_PATH: volume},
)
def evaluate(
    model:          str   = "tgn",
    checkpoint:     str   = None,
    dataset:        str   = "tgbl-wiki",
    num_neg:        int   = 999,
    seed:           int   = None,
    skip_standard:  bool  = False,
    standard_mrr:   float = None,
) -> dict:
    """
    Run Standard MRR + Recency MRR for a given model checkpoint.

    Parameters
    ----------
    model      : 'edgebank', 'tgn', 'graphmixer', 'tgat', 'fl_tgn', or 'fedlink'
    checkpoint : explicit path to checkpoint on the volume.
                 If omitted, resolved automatically (see below).
    dataset    : TGB dataset name (default 'tgbl-wiki')
    num_neg    : negatives per edge for both metrics (default 999)
    seed       : training seed — selects /data/checkpoints/{model}/{dataset}/run{seed}.pkl.
                 If None, the most recently modified checkpoint in that directory is used.
                 Also used as the negative-sampler seed (falls back to 42 when None).

    Returns
    -------
    dict with keys: model, dataset, standard_mrr, recency_mrr
    """
    import torch
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset

    sys.path.insert(0, "/repo")

    # ── Load dataset ──────────────────────────────────────────────────────────
    dataset_obj = PyGLinkPropPredDataset(
        name=dataset,
        root=DATASETS_DIR,
    )
    data       = dataset_obj.get_TemporalData()

    train_data = data[dataset_obj.train_mask]
    val_data   = data[dataset_obj.val_mask]
    test_data  = data[dataset_obj.test_mask]

    min_dst   = int(data.dst.min())
    max_dst   = int(data.dst.max())
    num_nodes = int(max(data.src.max(), data.dst.max())) + 1
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Resolve checkpoint path (not used by edgebank) ───────────────────────
    if checkpoint is None and model != "edgebank":
        ckpt_dir = os.path.join(CHECKPOINTS_DIR, model, dataset)
        if seed is not None:
            checkpoint = os.path.join(ckpt_dir, f"run{seed}.pkl")
        else:
            # Default: most recently modified .pkl in the checkpoint directory
            pkls = sorted(
                [f for f in os.listdir(ckpt_dir) if f.endswith(".pkl")],
                key=lambda f: os.path.getmtime(os.path.join(ckpt_dir, f)),
                reverse=True,
            )
            if not pkls:
                raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
            checkpoint = os.path.join(ckpt_dir, pkls[0])
            print(f"[eval] No seed specified — using latest checkpoint: {checkpoint}")

    # ── Negative-sampler seed (falls back to 42 when training seed not given) ─
    neg_seed = seed if seed is not None else 42

    # ── Instantiate and load model ────────────────────────────────────────────
    from models.tgn.model import TPNetTGN
    from models.graphmixer.model import GraphMixerModel
    from models.tgat.model import TGATModel
    from models.tpnet.model import TPNetModel
    from models.fl_tgn.model import FederatedTGN
    from models.fedlink.model import FedLink
    from models.edgebank.model import EdgeBankModel

    if model == "edgebank":
        # No checkpoint needed — warmup() builds memory from train+val
        m = EdgeBankModel()
        m.load_checkpoint()

    elif model == "tgn":
        m = TPNetTGN(
            checkpoint_path=checkpoint,
            num_nodes=num_nodes,
            msg_dim=data.msg.shape[1],
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
        )
        m.load_checkpoint()

    elif model == "tpnet":
        m = TPNetModel(
            checkpoint_path=checkpoint,
            num_nodes=num_nodes,
            msg_dim=data.msg.shape[1],
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
        )
        m.load_checkpoint()

    elif model == "tgat":
        m = TGATModel(
            checkpoint_path=checkpoint,
            num_nodes=num_nodes,
            msg_dim=data.msg.shape[1],
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
        )
        m.load_checkpoint()

    elif model == "graphmixer":
        m = GraphMixerModel(
            checkpoint_path=checkpoint,
            num_nodes=num_nodes,
            msg_dim=data.msg.shape[1],
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
        )
        m.load_checkpoint()

    elif model == "fl_tgn":
        # checkpoint may be a single path (replicated across clients) or a list
        paths = checkpoint if isinstance(checkpoint, list) else [checkpoint] * 4
        m = FederatedTGN(
            checkpoint_paths=paths,
            num_nodes=num_nodes,
            msg_dim=data.msg.shape[1],
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
        )
        m.load_checkpoint()

    elif model == "fedlink":
        paths    = checkpoint if isinstance(checkpoint, list) else [checkpoint] * 4
        num_users = int(data.src.max()) + 1
        num_pages = max_dst - min_dst + 1
        m = FedLink(
            checkpoint_paths=paths,
            num_users=num_users,
            num_pages=num_pages,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            min_dst_idx=min_dst,
            device=device,
        )
        m.load_checkpoint()

    else:
        raise ValueError(f"Unknown model '{model}'. Choose from: edgebank, tgn, tgat, graphmixer, tpnet, fl_tgn, fedlink")

    # ── Run evaluation ────────────────────────────────────────────────────────
    from evaluate.evaluator import Evaluator

    ev = Evaluator(
        dataset=dataset_obj,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        first_dst_id=min_dst,
        last_dst_id=max_dst,
        dataset_name=dataset,
        neg_cache_dir=os.path.join(VOLUME_PATH, "neg_cache"),
        num_neg=num_neg,
        seed=neg_seed,
    )
    results = ev.run(m, model_name=model, skip_standard=skip_standard, standard_mrr=standard_mrr)

    # ── Log to MLflow on Modal Volume ─────────────────────────────────────────
    _mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:////{VOLUME_PATH}/mlflow.db")
    mlflow.set_tracking_uri(_mlflow_uri)
    mlflow.set_experiment("dyngrapheval-eval")
    with mlflow.start_run(run_name=f"{model}_{dataset}_seed{seed}"):
        mlflow.set_tags({"model": model, "dataset": dataset, "seed": str(seed)})
        mlflow.log_params({
            "model":      model,
            "dataset":    dataset,
            "seed":       seed,
            "num_neg":    num_neg,
            "checkpoint": str(checkpoint),
        })
        mlflow.log_metrics(_flatten_results(results))
        # Save result JSON to volume and log as artifact
        results_dir = os.path.join(VOLUME_PATH, "results")
        os.makedirs(results_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        volume_path = os.path.join(results_dir, f"{model}_{dataset}_{ts}.json")
        per_event_path = os.path.splitext(volume_path)[0] + ".per_event.jsonl"
        digest = hashlib.sha256()
        count = 0
        with open(per_event_path, "wb") as per_event_file:
            for protocol_key in ("recency_frozen", "recency_online"):
                for event in results[protocol_key].pop("_per_event"):
                    line = (json.dumps(event, sort_keys=True) + "\n").encode()
                    per_event_file.write(line)
                    digest.update(line)
                    count += 1
        results["per_event_artifact"] = {
            "path": per_event_path,
            "sha256": digest.hexdigest(),
            "n_records": count,
            "format": "jsonl",
        }
        with open(volume_path, "w") as f:
            json.dump(results, f, indent=2)
        mlflow.log_artifact(volume_path, artifact_path="results")
        mlflow.log_artifact(per_event_path, artifact_path="results")
        if checkpoint and os.path.isfile(str(checkpoint)):
            mlflow.log_artifact(checkpoint, artifact_path="checkpoints")

    volume.commit()
    print(f"[eval] Results saved to volume: {volume_path}")

    return results


@app.local_entrypoint()
def main(
    model:         str   = "tgn",
    checkpoint:    str   = None,
    dataset:       str   = "tgbl-wiki",
    num_neg:       int   = 999,
    seed:          int   = None,
    skip_standard: bool  = False,
    standard_mrr:  float = None,
):
    """
    CLI entrypoint.

    Examples:
        modal run deploy/modal/eval.py --model tgn                    # latest checkpoint
        modal run deploy/modal/eval.py --model tgn --seed 42          # run42.pkl
        modal run deploy/modal/eval.py --model tgn --seed 123         # run123.pkl
        modal run deploy/modal/eval.py --model tgn --checkpoint /data/checkpoints/tgn/tgbl-wiki/run42.pkl
    """
    result = evaluate.remote(
        model=model,
        checkpoint=checkpoint,
        dataset=dataset,
        num_neg=num_neg,
        seed=seed,
        skip_standard=skip_standard,
        standard_mrr=standard_mrr,
    )
    print(json.dumps(result, indent=2))

    # Save to results/ with a timestamp so runs aren't overwritten
    os.makedirs("results", exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join("results", f"{model}_{dataset}_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved → {out_path}")

    # ── Log to local MLflow (no volume sync needed) ───────────────────────────
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("dyngrapheval-eval")
    with mlflow.start_run(run_name=f"{model}_{dataset}_seed{seed}"):
        mlflow.set_tags({"model": model, "dataset": dataset, "seed": str(seed)})
        mlflow.log_params({
            "model":   model,
            "dataset": dataset,
            "seed":    seed,
            "num_neg": num_neg,
        })
        mlflow.log_metrics(_flatten_results(result))
        mlflow.log_artifact(out_path, artifact_path="results")
    print("MLflow run logged locally → run `mlflow ui` to view")
