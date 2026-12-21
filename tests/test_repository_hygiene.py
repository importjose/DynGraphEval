"""Regression tests for the lean repository and evidence policy."""
import ast
import glob
import json
import os
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RepositoryHygieneTest(unittest.TestCase):
    @unittest.skipIf(os.environ.get("DYNGRAPHEVAL_DEPLOYMENT_TEST") == "1",
                     "curated evidence is intentionally excluded from HPC deployment")
    def test_curated_result_evidence_is_fully_classified(self):
        evidence = ROOT / "evidence" / "results"
        registry = json.loads((evidence / "registry.json").read_text())["artifacts"]
        json_files = {p.name for p in evidence.glob("*.json") if p.name != "registry.json"}
        self.assertEqual(set(registry), json_files)
        for name, entry in registry.items():
            self.assertIn(entry["validity_status"], {"valid", "invalid", "unresolved"}, name)
            if entry["validity_status"] != "valid":
                self.assertTrue(entry.get("exclusion_reason"), name)

    def test_viewer_excludes_invalid_and_unclassified_by_default(self):
        source = (ROOT / "viewer.py").read_text()
        tree = ast.parse(source)
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "load_results")
        namespace = {"json": json, "glob": glob, "os": os,
                     "REGISTRY_FILE": "registry.json",
                     "K_KEYS": [f"k{k}" for k in (10, 20, 50, 100, 500, 999)]}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "viewer.py", "exec"), namespace)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "registry.json").write_text(json.dumps({"artifacts": {
                "valid.json": {"validity_status": "valid"},
                "invalid.json": {"validity_status": "invalid"},
            }}))
            payload = {"model": "tgn", "dataset": "toy", "recency_mrr": 0.5}
            for name in ("valid.json", "invalid.json", "unclassified.json"):
                (root / name).write_text(json.dumps(payload))
            records = namespace["load_results"](tmp)
            self.assertEqual([record["file"] for record in records], ["valid.json"])
            records = namespace["load_results"](tmp, include_invalid=True)
            self.assertEqual({record["file"] for record in records},
                             {"valid.json", "invalid.json"})

    def test_identical_vendor_patches_have_one_source_of_truth(self):
        patch_dirs = sorted((ROOT / "models").glob("*/patches"))
        self.assertGreaterEqual(len(patch_dirs), 12)
        for patch_dir in patch_dirs:
            for name in ("EarlyStopping.py", "evaluate_models_utils.py"):
                path = patch_dir / name
                self.assertTrue(path.is_symlink(), path)
                self.assertEqual(path.resolve(), (ROOT / "models" / "shared_patches" / name).resolve())

    def test_project_is_non_package_and_locked(self):
        config = (ROOT / "pyproject.toml").read_text()
        self.assertIn("package = false", config)
        self.assertNotIn("tool.hatch.build", config)
        self.assertTrue((ROOT / "uv.lock").is_file())

    @unittest.skipIf(os.environ.get("DYNGRAPHEVAL_DEPLOYMENT_TEST") == "1",
                     "legacy archive is intentionally excluded from HPC deployment")
    def test_legacy_colab_files_are_quarantined(self):
        archive = ROOT / "archive" / "legacy-colab"
        self.assertTrue((archive / "README.md").is_file())
        self.assertFalse((ROOT / "eval.ipynb").exists())
        self.assertFalse((ROOT / "models" / "train.ipynb").exists())
        self.assertFalse((ROOT / "config.yaml").exists())


if __name__ == "__main__":
    unittest.main()
