"""CPU-only regression tests for Phase 1 seed and intervention correctness."""
import ast
import math
import sys
import textwrap
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class Phase1CorrectnessTest(unittest.TestCase):
    def test_all_trainers_validate_on_the_final_epoch(self):
        patches = sorted((ROOT / "models").glob("*/patches/train_link_prediction.py"))
        for path in patches:
            source = path.read_text()
            self.assertIn(
                "if (epoch + 1) % VAL_EVERY_N_EPOCHS != 0 and (epoch + 1) != args.num_epochs:",
                source,
            )

    def test_hpc_attempts_isolate_trainer_state(self):
        source = (ROOT / "hpc" / "slurm" / "_common.sh").read_text()
        self.assertIn('mkdir -p "$RUN_DIR/trainer"', source)
        self.assertIn('ln -s "$RUN_DIR/trainer" "$JOB_REPO_DIR/saved_models"', source)

    def test_core_trainers_use_timestamp_aware_canonical_batches(self):
        for model in ("tgn", "tgn_fixed_enc", "tgn_constant_input", "tgn_no_enc",
                      "tgat", "tgat_fixed_enc", "tgat_constant_input", "tgat_no_enc",
                      "graphmixer", "graphmixer_constant_input", "graphmixer_no_enc"):
            source = (ROOT / "models" / model / "patches" /
                      "train_link_prediction.py").read_text()
            self.assertIn("get_timestamp_grouped_idx_data_loader", source, model)
            self.assertIn("complete_timestamp_prefix_length", source, model)
            self.assertIn("DYNGRAPHEVAL_MAX_TRAIN_EVENTS", source, model)
            self.assertIn("DYNGRAPHEVAL_MAX_VAL_EVENTS", source, model)

    def test_bin_trainers_use_timestamp_aware_canonical_batches(self):
        for model in ("tgn_time_scale", "tgat_time_scale", "graphmixer_time_scale"):
            source = (ROOT / "models" / model / "patches" /
                      "train_link_prediction.py").read_text()
            self.assertIn("get_timestamp_grouped_idx_data_loader", source, model)
            self.assertIn("complete_timestamp_prefix_length", source, model)

    def test_core_constant_input_and_graphmixer_zero_variants_are_wired(self):
        evaluator = (ROOT / "hpc" / "eval.py").read_text()
        smoke = (ROOT / "hpc" / "slurm" / "smoke_phase1.sh").read_text()
        for variant in ("tgn_constant_input", "tgat_constant_input",
                        "graphmixer_constant_input", "graphmixer_no_enc"):
            self.assertTrue((ROOT / "models" / variant / "train.py").is_file())
            self.assertTrue((ROOT / "hpc" / "slurm" / f"train_{variant}.sh").is_file())
            self.assertIn(variant, evaluator)
            self.assertIn(variant, smoke)
        graph_patch = (ROOT / "models" / "graphmixer" / "patches" /
                       "train_link_prediction.py").read_text()
        self.assertIn('parameter.requires_grad = True', graph_patch)
        self.assertIn('os.environ.get("ZERO_TIME_ENCODER", "0")', graph_patch)

    def test_all_trainers_use_requested_seed(self):
        patches = sorted((ROOT / "models").glob("*/patches/train_link_prediction.py"))
        self.assertGreaterEqual(len(patches), 12)
        for path in patches:
            source = path.read_text()
            self.assertIn('base_seed = int(os.environ.get("DYNGRAPHEVAL_SEED", "0"))', source)
            self.assertIn("actual_seed = base_seed + run", source)
            self.assertIn("set_random_seed(seed=actual_seed", source)
            self.assertIn("args.seed = actual_seed", source)
            self.assertNotIn("set_random_seed(seed=run", source)
            self.assertNotIn('"seed":                     run,', source)

    def test_launcher_derives_requested_seed_from_prefix(self):
        source = (ROOT / "src" / "TGB_TPNet" / "_launch.py").read_text()
        tree = ast.parse(source)
        self.assertIsNotNone(tree)
        self.assertIn('os.environ["DYNGRAPHEVAL_SEED"] = match.group(1)', source)
        self.assertIn('re.fullmatch(r"run(-?\\d+)", prefix)', source)

    def test_noenc_training_patch_precedes_backbone_construction(self):
        for model in ("tgn_no_enc", "tgat_no_enc"):
            source = (ROOT / "models" / model / "patches" /
                      "train_link_prediction.py").read_text()
            intervention = source.index('if os.environ.get("ZERO_TIME_ENCODER", "0") == "1":')
            tgat_construction = source.index("if args.model_name == 'TGAT':", intervention)
            self.assertLess(intervention, tgat_construction)
            branch_end = source.index("elif args.model_name == 'TPNet':", tgat_construction)
            self.assertNotIn("ZERO_TIME_ENCODER", source[tgat_construction:branch_end])

    def test_fixed_encoder_applies_after_any_backbone(self):
        for model in ("tgn_fixed_enc", "tgat_fixed_enc"):
            source = (ROOT / "models" / model / "patches" /
                      "train_link_prediction.py").read_text()
            tgat_construction = source.index("if args.model_name == 'TGAT':")
            intervention = source.index('if os.environ.get("FREEZE_TIME_ENCODER", "0") == "1":')
            predictor = source.index("if args.model_name == 'NAT':", intervention)
            self.assertLess(tgat_construction, intervention)
            self.assertLess(intervention, predictor)
            self.assertIn("if not frozen:", source[intervention:predictor])

    def test_tgn_evaluation_uses_canonical_batches_and_updates_after_scoring(self):
        source = (ROOT / "models" / "tgn" / "model.py").read_text()
        evaluate_start = source.index("    def evaluate(")
        evaluate_source = source[evaluate_start:]
        self.assertIn("self._canonical_batch_bounds(times, self.batch_size)", evaluate_source)
        self.assertIn("for start, end in pbar:", evaluate_source)
        self.assertNotIn("range(0, n, self.batch_size)", evaluate_source)
        score = evaluate_source.index("for idx, neg_batch in enumerate(neg_batch_list):")
        update = evaluate_source.index("# ── Update memory with positive batch", score)
        self.assertLess(score, update)

    def test_tgn_warmup_is_eval_mode_and_canonically_batched(self):
        source = (ROOT / "models" / "tgn" / "model.py").read_text()
        start = source.index("    def warmup(")
        end = source.index("    @torch.no_grad()", start)
        warmup_source = source[start:end]
        self.assertIn("self.backbone.eval()", warmup_source)
        self.assertIn("self.link_predictor.eval()", warmup_source)
        self.assertIn("self._canonical_batch_bounds(times, self.batch_size)", warmup_source)
        self.assertNotIn("range(0, n, self.batch_size)", warmup_source)

    def test_noenc_evaluation_zeroes_encoder_before_warmup(self):
        source = (ROOT / "hpc" / "eval.py").read_text()
        start = source.index("    _TIME_GRAN_WIDTHS =")
        end = source.index("    # ── Load dataset", start)
        snippet = textwrap.dedent(source[start:end])

        class TimeEncoder:
            time_dim = 3

            def forward(self, timestamps):
                return timestamps

        modules = {key: types.ModuleType(key) for key in
                   ("models", "models.tgn", "models.tgn.tpnet_components")}
        modules["models.tgn.tpnet_components"].TimeEncoder = TimeEncoder

        class FakeTensor:
            shape = (2, 4)
            device = "cpu"
            dtype = "float32"

        fake_torch = types.SimpleNamespace(
            zeros=lambda *shape, **kwargs: (shape, kwargs), floor=math.floor)
        namespace = {"torch": fake_torch, "args": types.SimpleNamespace(model="tgat_no_enc"),
                     "_log": lambda _: None}
        with patch.dict(sys.modules, modules):
            exec(snippet, namespace)
            namespace["_apply_time_encoding_patch"]("tgat_no_enc")
            output = TimeEncoder().forward(FakeTensor())
        self.assertEqual(output[0], (2, 4, 3))
        self.assertEqual(output[1], {"device": "cpu", "dtype": "float32"})


if __name__ == "__main__":
    unittest.main()
