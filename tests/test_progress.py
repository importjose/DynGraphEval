import unittest

from scripts.progress import Progress


class ProgressTest(unittest.TestCase):
    def test_phase_transitions_and_metrics(self):
        state = Progress()
        state.update("── Epoch 5/50 ──")
        state.update("Epoch 5 | batch 6 | loss: 0.4303:  1%|▌  | 6/552 [00:02<03:01, 3it/s]")
        self.assertIn("loss 0.4303", state.render(100))
        self.assertIn("6/552", state.render(100))
        state.update("  Validating (11625 batches × 2 edges)")
        self.assertNotIn("loss", state.render(100))
        state.update("[val] batch 7, loss: 0.63, running mrr: 0.1234:  0%| | 7/11625 [00:07<3:10:00, 1s/it]")
        self.assertIn("Epoch 5/50 Validation", state.render(100))
        self.assertIn("MRR 0.1234", state.render(100))
        self.assertLessEqual(len(state.render(40)), 40)
        state.update("[eval] Job local")
        self.assertEqual(state.render(80), "Epoch 5/50 Test")
        self.assertFalse(state.done)
        state.update("[17:00] Results saved to: metrics.json")
        self.assertTrue(state.done)

    def test_traceback_stops_viewer(self):
        state = Progress()
        state.update("Traceback (most recent call last):")
        self.assertTrue(state.done)
        self.assertIn("run.log", state.render(80))
