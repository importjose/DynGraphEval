"""CPU-only tests for run and dataset provenance helpers."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("provenance", ROOT / "scripts" / "provenance.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeTemporalData:
    def __init__(self, src, dst, times):
        self.src = FakeTensor(src)
        self.dst = FakeTensor(dst)
        self.t = FakeTensor(times)


class ProvenanceTest(unittest.TestCase):
    def test_file_hash_changes_with_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "artifact"
            path.write_bytes(b"one")
            first = MODULE.sha256_file(path)
            path.write_bytes(b"two")
            self.assertNotEqual(first, MODULE.sha256_file(path))

    def test_dataset_fingerprint_is_deterministic_and_split_sensitive(self):
        train = FakeTemporalData([1], [2], [1.0])
        test = FakeTemporalData([1], [3], [2.0])
        first = MODULE.fingerprint_temporal_data(("train", train), ("test", test))
        second = MODULE.fingerprint_temporal_data(("train", train), ("test", test))
        self.assertEqual(first, second)
        changed = MODULE.fingerprint_temporal_data(
            ("train", train), ("test", FakeTemporalData([1], [4], [2.0])))
        self.assertNotEqual(first["processed_fingerprint"],
                            changed["processed_fingerprint"])
        self.assertEqual(first["splits"]["test"]["count"], 1)
        wiki = MODULE.fingerprint_temporal_data(
            ("train", train), ("test", test), dataset_name="tgbl-wiki")
        self.assertEqual(wiki["timestamp_unit"], "seconds")
        self.assertEqual(wiki["timestamp_origin"], "relative_observation_start")
        self.assertEqual(wiki["timestamp_unit_verification"], "verified")


if __name__ == "__main__":
    unittest.main()
