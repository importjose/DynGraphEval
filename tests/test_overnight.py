import unittest
from scripts.overnight import schedule


class OvernightTest(unittest.TestCase):
    def test_refills_slots_and_continues_after_failure(self):
        active = set()
        starts = []

        class Worker:
            def __init__(self, name):
                self.name = name
                self.remaining = 5 if name == "A" else 1

            def poll(self):
                self.remaining -= 1
                if self.remaining > 0:
                    return None
                active.remove(self.name)
                return int(self.name == "B")

        def launch(name):
            active.add(name)
            starts.append(set(active))
            return Worker(name)

        failed = schedule(list("ABCD"), launch, lambda n: n != "D", lambda msg: None, 0)
        self.assertEqual(failed, ["B", "D"])
        self.assertEqual(starts, [set("A"), set("AB"), set("AC"), set("AD")])

    def test_standalone_test_commands(self):
        from pathlib import Path
        from scripts.overnight import eval_command
        data = Path("/tmp/data")
        for model in ("tgat", "tgat_no_enc"):
            checkpoint = data / model / "seed2/run/checkpoint.pkl"
            out = data / "overnight-cpu/A2"
            cmd = eval_command(data, checkpoint, out)
            self.assertEqual(cmd[2], "hpc/eval.py")
            self.assertIn("--standalone", cmd)
            self.assertNotIn("--quick-test", cmd)
            for flag, value in [("--seed", "2"), ("--model", model),
                                ("--checkpoint", str(checkpoint)),
                                ("--output", str(out / "metrics.json")),
                                ("--score-cache", str(out / "scores.sqlite"))]:
                self.assertEqual(cmd[cmd.index(flag)+1], value)
