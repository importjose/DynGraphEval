"""Construct matched Wiki lists and replay saved CPU scores without retraining."""
from collections import defaultdict
from contextlib import closing
from itertools import groupby
import json
from pathlib import Path
import sqlite3

import numpy as np
from tqdm import tqdm

from evaluate.score_cache import ScoreCache
from scripts.study_analysis import locate, require, sha256_file, tgb_root

KS = (1, 2, 4, 8, 16, 32)
MIX_K = (4, 8, 16, 32)
DRAW_SEEDS = tuple(range(20))
BASELINES = ("unseen_first", "familiar_first", "most_recent", "popularity")


def compare(positive, alternatives):
    """Twice the rank penalty, with midranks for exact ties."""
    return (alternatives > positive).astype(np.uint8) * 2 + (alternatives == positive)


def rr(penalty):
    return 2.0 / (2.0 + penalty.sum(axis=-1))


def history_rows(src, dst, times, start, selected):
    """Expose the state before each timestamp, including past test events."""
    require(np.all(times[1:] >= times[:-1]), "Unsorted Wiki stream")
    history = defaultdict(dict)
    counts = np.zeros(int(dst.max()) + 1, dtype=np.int64)
    for t, group in groupby(range(len(times)), times.__getitem__):
        ids = list(group)
        forbidden = defaultdict(set)
        for i in ids:
            forbidden[src[i]].add(dst[i])
        for i in ids:
            if i >= start and i-start in selected:
                yield i-start, history[src[i]], counts, forbidden[src[i]]
        for i in ids:
            h = history[src[i]]
            # Latest event first, reverse input order for simultaneous edits,
            # as in the original recency candidate generator.
            h.pop(dst[i], None)
            h[dst[i]] = t
            counts[dst[i]] += 1


def sample(pool, width, index, family):
    width = min(len(pool), width)
    return np.stack([np.random.default_rng([seed, index, family]).choice(
        pool, size=width, replace=False) for seed in DRAW_SEEDS])


def build(data, info, selected, out):
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
    from scripts.provenance import fingerprint_temporal_data
    ds = PyGLinkPropPredDataset(name="tgbl-wiki", root=tgb_root(data / "datasets"))
    graph = ds.get_TemporalData()
    identity = fingerprint_temporal_data(("train", graph[ds.train_mask]),
                                         ("validation", graph[ds.val_mask]),
                                         ("test", graph[ds.test_mask]), dataset_name="tgbl-wiki")
    ds.load_test_ns()
    src, dst, times = (x.numpy() for x in (graph.src, graph.dst, graph.t))
    start = len(src) - int(ds.test_mask.sum())
    require(np.array_equal(np.flatnonzero(ds.test_mask.numpy()), np.arange(start, len(src))),
            "Expected final contiguous test split")
    n = len(selected)
    width = max(KS)
    official = np.full((n, 999), -1, np.int32)
    count = np.zeros(n, int)
    recent = np.full((n, 999), -1, np.int16)
    observed_new = np.zeros(n, int)
    draws = np.full((n, len(DRAW_SEEDS), width), -1, np.int16)
    unseen = np.full_like(draws, -1)
    prior_draws = np.full_like(draws, -1)
    reference = {}
    with locate(data, "A", 0).with_suffix(".per_event.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            if record["history_policy"] == "online":
                reference[record["event_index"]] = record["candidate_ids"]
    baseline = np.zeros((4, n, 999), np.uint8)
    rows = history_rows(src, dst, times, start, set(selected))
    for j, (i, h, popularity, forbidden) in enumerate(tqdm(rows, total=n, desc="Candidate lists")):
        u, v, t = src[start+i], dst[start+i], times[start+i]
        require(i == selected[j] and (v not in h) == (info.strict_online_stratum.iat[j] == "explore"),
                f"Stream mismatch at {i}")
        pool = np.asarray(ds.negative_sampler.query_batch(
            np.array([u]), np.array([v]), np.array([t]), split_mode="test")[0], dtype=int)
        require(len(np.unique(pool)) == len(pool) and not np.isin(pool, list(forbidden)).any(),
                f"Duplicate or simultaneous positive at {i}")
        count[j] = len(pool)
        official[j, :len(pool)] = pool
        # Every history candidate must be present in the original benchmark list.
        positions = np.full(len(popularity), -1, dtype=int)
        positions[pool] = np.arange(len(pool))
        hist = [w for w in reversed(h) if w not in forbidden][:999]
        require(hist == reference[i], f"Recency order mismatch at {i}")
        loc = positions[hist]
        require((loc >= 0).all() and len(hist) == info.online_count.iat[j],
                f"History coverage mismatch at {i}")
        recent[j, :len(hist)] = loc
        last = np.full(len(popularity), -np.inf)
        if h:
            last[list(h)] = list(h.values())
        familiar = np.isfinite(last)
        new = np.flatnonzero(~familiar[pool] & (popularity[pool] > 0))
        require(len(new) == info.nonhistorical_pool_size.iat[j], f"Incomplete unfamiliar pool at {i}")
        observed_new[j] = len(new)
        for k, values in enumerate((~familiar, familiar, last, popularity)):
            baseline[k, j, :len(pool)] = compare(values[v], values[pool])
        prior = np.flatnonzero(popularity[pool] > 0)
        require(len(prior) >= width, f"Too few prior pages at {i}")
        for target, eligible, family in ((draws, np.arange(len(pool)), 0), (unseen, new, 1),
                                         (prior_draws, prior, 2)):
            subset = sample(eligible, width, int(i), family)
            target[j, :, :subset.shape[1]] = subset
    require((count > 0).all(), "Incomplete candidate lists")
    fields = dict(event=selected, src=src[start+selected], dst=dst[start+selected],
                  timestamp=times[start+selected], official=official, count=count, recent=recent,
                  unfamiliar=unseen, standard=draws, prior_standard=prior_draws, n_unfamiliar=observed_new,
                  draw_seeds=DRAW_SEEDS, stream=identity["processed_fingerprint"])
    np.savez_compressed(out / "candidates.npz", **fields)
    return fields, baseline


def cache_path(path, metrics, data):
    if path.parent.name in ("A2", "B2", "C2", "D2"):
        return path.with_name("scores.sqlite")
    ckpt = Path(metrics["checkpoint_path"])
    return data / ckpt.relative_to(*ckpt.parts[:ckpt.parts.index("runs")]).with_name("test-scores.sqlite")


def replay(data, scores, lists, baseline, out):
    """Use the SAME full-list scores for every controlled subset of each event."""
    selected = lists["event"]
    n = len(selected)
    penalty = np.zeros((12 + len(BASELINES), n, 999), np.uint8)
    penalty[12:] = baseline
    keys = [ScoreCache.key(u+1, v+1, t, pages[:count]+1)
            for u, v, t, pages, count in zip(lists["src"], lists["dst"], lists["timestamp"],
                                             lists["official"], lists["count"])]
    valid = lists["recent"] >= 0
    audit = {}
    identities = []
    for run in tqdm(range(12), desc="Verify and replay saved scores"):
        cell, seed = divmod(run, 3)
        name = "ABCD"[cell]+str(seed)
        path = locate(data, name[0], seed)
        m = json.loads(path.read_text())
        cache = cache_path(path, m, data)
        require(cache.is_file(), f"Missing saved CPU scores: {cache}")
        with closing(sqlite3.connect(cache.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            identity = json.loads(db.execute("SELECT identity FROM metadata WHERE id=1").fetchone()[0])
            require(identity["weights"] == m["checkpoint_sha256"] and identity["model"] == m["model"]
                    and identity["device"] == "cpu" and identity.get("scoring_mode", "legacy") == "legacy"
                    and identity["stream"] == m["dataset_identity"]["processed_fingerprint"] == lists["stream"],
                    f"{name} score cache mismatch")
            identities.append(identity)
            for j, key in enumerate(keys):
                row = db.execute("SELECT scores FROM scores WHERE key=?", (key,)).fetchone()
                require(row is not None, f"{name} missing official scores for event {selected[j]}")
                vals = np.frombuffer(row[0], dtype="<f4")
                require(len(vals) == lists["count"][j]+1 and np.isfinite(vals).all(), "Corrupt scores")
                penalty[run, j, :len(vals)-1] = compare(vals[0], vals[1:])
        require(np.array_equal(rr(penalty[run]), scores["standard"][cell, seed]),
                f"{name} saved scores do not reproduce standard ranks")
        replayed = rr(np.take_along_axis(penalty[run], lists["recent"], axis=1) * valid)
        replayed[~valid.any(axis=1)] = np.nan
        audit[name] = replayed
    require(len({m["features"] for m in identities}) == 1, "Inconsistent edge features")
    (out / "cache_identity.json").write_text(json.dumps(identities, indent=2))
    np.savez_compressed(out / "online_replay.npz", event=selected, **audit)
    return penalty, np.stack(list(audit.values())).reshape(4, 3, n)


def evaluate_lists(penalty, rows, positions):
    """Average per-event reciprocal ranks across draws before doing inference."""
    n, draws, k = positions.shape
    require(n == len(rows) and k > 0 and (positions >= 0).all(), "Invalid or padded candidate")
    result = np.empty((len(penalty) + 1, n))
    for i, model in enumerate(penalty):
        result[i] = rr(model[rows[:, None, None], positions]).mean(axis=1)
    # Expected MRR of a uniform random permutation, not an all-tied score.
    result[-1] = np.mean(1. / np.arange(1, k+2))
    return result
