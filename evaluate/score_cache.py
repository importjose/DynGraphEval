"""Durable query scores for stateless TGAT. Replay through the original metrics."""
import hashlib
import json
import sqlite3
import struct

import numpy as np


class ScoreCache:
    def __init__(self, path, identity):
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, identity TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS scores (key BLOB PRIMARY KEY, scores BLOB)")
        value = json.dumps(identity, sort_keys=True)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (value,))
        if self.db.execute("SELECT identity FROM metadata WHERE id=1").fetchone()[0] != value:
            self.db.close()
            raise ValueError("Score cache belongs to a different model, dataset or implementation")
        self.hits = self.writes = 0

    @staticmethod
    def key(src, dst, timestamp, negatives):
        digest = hashlib.sha256(struct.pack("<qqd", int(src), int(dst), float(timestamp)))
        digest.update(np.asarray(negatives, dtype="<i8").tobytes())
        return digest.digest()

    def get(self, key, count):
        row = self.db.execute("SELECT scores FROM scores WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        scores = np.frombuffer(row[0], dtype="<f4")
        if len(scores) != count + 1 or not np.isfinite(scores).all():
            raise ValueError("Corrupt test score record")
        self.hits += 1
        return float(scores[0]), scores[1:].copy()

    def put(self, key, positive, negatives):
        scores = np.asarray([positive, *negatives], dtype="<f4")
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite test score")
        self.db.execute("INSERT OR IGNORE INTO scores VALUES (?,?)", (key, scores.tobytes()))
        self.writes += 1

    def flush(self):
        self.db.commit()

    def close(self):
        self.flush()
        self.db.close()


def quick_indices(times):
    """One intact timestamp group per 20 chronological groups, fixed across runs."""
    times = np.asarray(times)
    if not len(times) or np.any(times[1:] < times[:-1]):
        raise ValueError("Expected a nonempty chronological test split")
    boundaries = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1, len(times)]
    n = len(boundaries) - 1
    rng = np.random.default_rng(0)
    groups = [rng.integers(i, min(i + 20, n)) for i in range(0, n, 20)]
    return np.concatenate([np.arange(boundaries[i], boundaries[i + 1]) for i in groups])
