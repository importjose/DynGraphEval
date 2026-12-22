"""Plan or submit the Phase 3 TGAT grid from the Athene login node."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

GRID = tuple(f"{c}{s}" for s in range(3) for c in "ABCD")
FILES = {"tgbl-comment_edgelist.csv": 1677660933, "tgbl-comment_val_ns.pkl": 1625627573,
         "tgbl-comment_test_ns.pkl": 1622114104}


def stage(cache):
    """Download on login. Leave memory-intensive preprocessing to one pilot."""
    cache.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, size in FILES.items():
        dest = cache / name
        if not dest.exists():
            missing.append(name)
        elif dest.stat().st_size != size:
            raise ValueError(f"Unexpected file size, check {dest}")
    if not missing:
        return
    from tgb.utils.info import DATA_URL_DICT
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        archive = Path(folder) / "comment.zip"
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(archive),
                        DATA_URL_DICT["tgbl-comment"]], check=True)
        with zipfile.ZipFile(archive) as z:
            for name in missing:
                if z.getinfo(name).file_size != FILES[name]:
                    raise ValueError(f"Unexpected archive version for {name}")
                with z.open(name) as src, (Path(folder)/name).open("xb") as out:
                    shutil.copyfileobj(src, out, length=2**20)
                os.link(Path(folder)/name, cache/name)


def verify(run, cell, mode, dataset="comment"):
    m = json.loads((run / "metrics.json").read_text())
    counts = m["evaluator_config"]["actual_event_counts"]
    expected = {"train": 31020155, "validation": 6647176, "test": 6647176}
    if dataset == "uci":
        expected = ({"train": 2000, "validation": 12, "test": 12} if mode == "pilot" else
                    {"train": 41884, "validation": 8975, "test": 8976})
        valid = counts == expected
        if mode == "full":
            valid = valid and (run/"scores.sqlite").is_file() and m["score_cache"]["computed"] > 0
    elif mode == "pilot":
        valid = all(n <= counts[k] < n+18 for k, n in
                    zip(expected, [100000, 1000, 1000]))
    else:
        valid = counts == expected
    policy = "historical" if cell[0] in "CD" else "nonhistorical_random"
    if not (valid and m["dataset"] == "tgbl-"+dataset and m["actual_seed"] == int(cell[1])
            and m["model"] == model(cell) and m["training_negative_policy"] == policy
            and m["tgat_scoring"] == "joint" and m["test_device"] in ("cuda", "cuda:0")
            and m["per_event_artifact"]["n_records"] == 2*counts["test"]
            and (run / "metrics.per_event.jsonl").stat().st_size):
        raise ValueError(f"{dataset} result mismatch for {cell} in {run}")


    artifact = m["per_event_artifact"]
    with (run / "metrics.per_event.jsonl").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != artifact["sha256"]:
            raise ValueError("Per-event output hash mismatch")


def require_pilot(root, dataset="comment"):
    for marker in (root/f"runs/tgbl-{dataset}").glob("*/seed*/[0-9]*/mode"):
        run = marker.parent
        if marker.read_text().strip() != dataset+"-pilot":
            continue
        if not (run/"status").exists() or (run/"status").read_text().strip() != "COMPLETE":
            continue
        cell = (run/f"{dataset}_cell").read_text().strip()
        if cell not in GRID:
            raise ValueError(f"Invalid pilot cell in {run}")
        verify(run, cell, "pilot", dataset)
        print("Verified pilot", run)
        return
    raise ValueError("No successful pilot found. Submit pilot and check its logs first.")


def model(cell):
    return "tgat" if cell[0] in "AC" else "tgat_no_enc"


def main(dataset="comment"):
    prefix = dataset.upper()
    uci = dataset == "uci"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "full"])
    parser.add_argument("cells", nargs="*")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    pilot = args.mode == "pilot"
    cells = args.cells or (["A0"] if pilot else list(GRID))
    if not set(cells) <= set(GRID) or len(set(cells)) != len(cells) or pilot and len(cells) != 1:
        parser.error("Use distinct cells A0 through D2, one per pilot.")
    root = Path(os.environ.get("DATA_DIR", "~/dyngrapheval-data")).expanduser().resolve()
    cache = root / f"datasets/tgbl_{dataset}"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    gpu = os.getenv(prefix+"_GPU", "v100")
    pilot_time, full_time = ("01:00:00", "08:00:00") if uci else ("04:00:00", "24:00:00")
    opts = ["--partition="+os.getenv(prefix+"_PARTITION", "longq7-mri"), "--gres=gpu:"+gpu+":1",
            "--cpus-per-task=4", "--nodes=1", "--ntasks=1", "--no-requeue",
            "--mem="+os.getenv(prefix+"_MEM", "32G" if uci else "128G"),
            "--time="+os.getenv(prefix+"_TIME", pilot_time if pilot else full_time)]
    if os.getenv(prefix+"_ACCOUNT"):
        opts.append("--account="+os.environ[prefix+"_ACCOUNT"])
    print(dataset, args.mode, *cells, *opts, revision, flush=True)
    if not args.submit:
        print("Plan only. Add --submit on the login node.")
        return
    for key in ("SBATCH_ARRAY_INX", "SBATCH_DEPENDENCY", "SBATCH_HOLD", "SBATCH_WAIT"):
        os.environ.pop(key, None)
    subprocess.run([".venv/bin/python", "-c",
                    "import torch,mlflow,tgb,numba; assert torch.version.cuda"], check=True)
    parent = root / "submissions"
    parent.mkdir(exist_ok=True, parents=True)
    batch = Path(tempfile.mkdtemp(prefix=dataset+"-"+args.mode+"-", dir=parent))
    print("Receipts and logs:", batch, flush=True)
    opts.extend([f"--output={batch}/%x-%j.out", f"--error={batch}/%x-%j.err"])

    def command(cell):
        return [*opts, f"--job-name={dataset}-{args.mode}-{cell}", "hpc/slurm/review_job.sh",
                *cell, str(root), gpu, revision, dataset+"-"+args.mode]

    subprocess.run(["sbatch", "--test-only", *command(cells[0])], check=True)
    if not pilot:
        require_pilot(root, dataset)
    if uci:
        from scripts.submit_uci import prepare
        from scripts.run_space import check_space
        check_space(root, "uci-" + args.mode, len(cells))
        prepare(root)
        check_space(root, "uci-" + args.mode, len(cells))
    elif not pilot:
        for name in ("ml_tgbl-comment.pkl", "ml_tgbl-comment_edge.pkl"):
            if not (cache/name).is_file() or not (cache/name).stat().st_size:
                parser.error("Run the single pilot first to build the processed cache.")
    if not uci:
        stage(cache)
    with (batch/"jobs.tsv").open("x", buffering=1) as receipt:
        print("cell\tjob_id\trun_dir\trevision", file=receipt)
        for cell in cells:
            answer = subprocess.check_output(["sbatch", "--parsable", *command(cell)], text=True)
            job = answer.strip().split(";")[0]
            if not job.isdigit():
                raise ValueError(f"Check queue before retrying: {answer!r}")
            run = root / f"runs/tgbl-{dataset}" / model(cell) / ("seed"+cell[1]) / job
            print(cell, job, run, revision, sep="\t", file=receipt)
            print(cell, job, run, flush=True)


if __name__ == "__main__":
    main()
