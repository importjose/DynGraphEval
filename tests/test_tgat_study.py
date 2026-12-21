"""Exercise the four-condition launcher and its receipts without Slurm."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.check_tgat_study import verify
from scripts.provenance import finalize_manifest, sha256_file

ROOT = Path(__file__).resolve().parents[1]


class StudyTests(unittest.TestCase):
    def test_submission_requires_preflight_and_clears_ablations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "hpc/slurm/submit_tgat_study_smoke.sh"
            script.parent.mkdir(parents=True)
            shutil.copy(ROOT / script.relative_to(root), script)
            python = root / ".venv/bin/python"
            python.parent.mkdir(parents=True)
            python.write_text('#!/bin/bash\nif [[ "$1" == scripts/check_tgat_study.py ]]; then exit "$CHECK"; fi\n')
            python.chmod(0o755)
            scheduler = root / "sbatch"
            scheduler.write_text(
                '#!/bin/bash\nset -eu\n'
                '[[ -z "${CONSTANT_TIME_INPUT:-}${ZERO_TIME_ENCODER:-}" ]]\n'
                'echo "$MODEL $TGAT_NEGATIVE_POLICY $SMOKE_EPOCHS $SEED" >> submitted\n')
            scheduler.chmod(0o755)
            env = dict(os.environ, PATH=tmp + ":" + os.environ["PATH"], CHECK="1",
                       CONSTANT_TIME_INPUT="1", ZERO_TIME_ENCODER="1")
            log = root / "submitted"
            self.assertNotEqual(subprocess.run(["bash", script], env=env).returncode, 0)
            self.assertFalse(log.exists())
            subprocess.run(["bash", script], env=dict(env, CHECK="0"), check=True)
            self.assertCountEqual(log.read_text().splitlines(), [
                f"{model} {policy} 1 0" for model in ("tgat", "tgat_no_enc")
                for policy in ("historical", "nonhistorical")])

    def test_receipts_pair_across_encoders_and_reject_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for policy in ("historical", "nonhistorical"):
                for model in ("tgat", "tgat_no_enc"):
                    folder = Path(tmp) / (policy + model)
                    folder.mkdir()
                    path = folder / "manifest.json"
                    paths.append(path)
                    checkpoint = folder / "checkpoint.pkl"
                    checkpoint.write_bytes(b"checkpoint")
                    path.write_text(json.dumps({
                        "experiment_id": model, "identity": {"dataset": "tgbl-wiki", "variant": model},
                        "artifacts": {"per_event": {"n_records": 20}}, "timestamps": {},
                        "dataset_identity": {"processed_fingerprint": "wiki"},
                        "evaluation": {}, "code": {"source_tree_sha256": "revision"}}))
                    (folder / "sampling.json").write_text(json.dumps({
                        "policy": "nonhistorical_random" if policy == "nonhistorical" else policy,
                        "seed": 0, "eligible": 12, "stream_sha256": "stream", "mask_sha256": "mask",
                        "epochs": [{"optimizer_steps": 2, "retained_events": 12, "schedule_sha256": policy}]}))
                    with patch.dict(os.environ, TGAT_NEGATIVE_POLICY=policy):
                        finalize_manifest(SimpleNamespace(manifest=path, checkpoint=checkpoint, actual_seed=0))
            verify(paths)
            with self.assertRaises(ValueError):
                verify(paths[:3] + [paths[0]])
            for receipt in paths:
                run = json.loads(receipt.read_text())
                run["scheduler"] = {"backend": "slurm", "job_id": receipt.parent.name}
                run["evaluation"]["requested_event_limits"] = {"train": 5000, "validation": 1000, "test": 500}
                for key in ("metrics", "per_event"):
                    artifact = receipt.with_name(key)
                    artifact.write_text("fixture")
                    run["artifacts"].setdefault(key, {}).update(path=str(artifact), sha256=sha256_file(artifact))
                receipt.write_text(json.dumps(run))
            with patch("scripts.provenance.capture_source", return_value={"source_tree_sha256": "revision"}):
                verify(paths, require_current=True)
                artifact.write_text("changed")
                with self.assertRaisesRegex(ValueError, "Changed per_event"):
                    verify(paths, require_current=True)
            with patch("scripts.provenance.capture_source", return_value={"source_tree_sha256": "different"}):
                with self.assertRaisesRegex(ValueError, "current Athene"):
                    verify(paths, require_current=True)
            original = json.loads(path.read_text())
            for key, value in (("mask_sha256", "different"), ("stream_sha256", "other")):
                path.write_text(json.dumps(dict(original, sampling=dict(original["sampling"], **{key: value}))))
                with self.assertRaises(ValueError):
                    verify(paths)
            original["sampling"]["epochs"][0]["schedule_sha256"] = "unpaired"
            path.write_text(json.dumps(original))
            with self.assertRaises(ValueError):
                verify(paths)
