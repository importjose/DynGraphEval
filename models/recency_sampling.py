"""Strict-prior TGAT negative schedules aligned to the full training stream."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

import numpy as np


@dataclass(frozen=True)
class SamplingSchedule:
    mask: np.ndarray
    negatives: np.ndarray
    metadata: dict


def _draw(rng, universe, excluded, available):
    """Uniform over unique IDs, preserving first-observation order for replay."""
    # Avoid constructing a large complement for almost every event. For dense
    # exclusions, materialize it once instead of repeatedly drawing invalid IDs.
    if 2 * available < len(universe):
        pool = [v for v in universe if not excluded(v)]
        return pool[rng.integers(available)]
    while True:
        v = universe[rng.integers(len(universe))]
        if not excluded(v):
            return v


def _gap(seconds):
    if seconds is None:
        return "no_source_history"
    for limit, label in ((3600, "under_1h"), (86400, "1h_to_1d"), (604800, "1d_to_1w")):
        if seconds < limit:
            return label
    return "1w_plus"


def build_schedule(src, dst, ts, policy, seed, epoch=0):
    """Sample once per eligible row. Zero in excluded slots is never a target."""
    if policy == "nonhistorical":
        policy = "nonhistorical_random"
    if policy not in ("historical", "nonhistorical_random"):
        raise ValueError(f"Unknown recency policy: {policy}")
    src, dst, ts = map(np.asarray, (src, dst, ts))
    if src.ndim != 1 or src.shape != dst.shape or src.shape != ts.shape:
        raise ValueError("Expected aligned one-dimensional training arrays")
    if not np.isfinite(ts).all() or (ts[1:] < ts[:-1]).any():
        raise ValueError("Training timestamps must be finite and sorted")
    if len(src) and any(a.dtype.kind not in "iu" for a in (src, dst)):
        raise ValueError("Expected integer node IDs")

    rng = np.random.Generator(np.random.PCG64([int(seed), int(epoch)]))
    mask = np.zeros(len(src), dtype=bool)
    negatives = np.zeros(len(src), dtype=np.int64)
    seen, universe = set(), []
    visited, history = defaultdict(set), defaultdict(list)
    last = {}
    retained_sources = set()
    counts = Counter(eligible=0, historical_empty=0, nonhistorical_empty=0, both_empty=0)
    strata = {key: defaultdict(Counter) for key in ("gap", "novelty", "prior_unique_destinations")}

    start = 0
    while start < len(ts):
        end = start
        positives = defaultdict(set)
        while end < len(ts) and ts[end] == ts[start]:
            positives[src[end]].add(dst[end])
            end += 1

        for i in range(start, end):
            u = src[i]
            prior, blocked = visited[u], positives[u]
            n_hist = len(prior) - len(prior & blocked)
            n_new = len(seen) - len(seen & blocked) - n_hist
            if n_hist and n_new:
                reason = "eligible"
                mask[i] = True
                retained_sources.add(u)
                if policy == "historical":
                    negatives[i] = _draw(rng, history[u], blocked.__contains__, n_hist)
                else:
                    negatives[i] = _draw(rng, universe, lambda v: v in prior or v in blocked, n_new)
            elif n_hist:
                reason = "nonhistorical_empty"
            elif n_new:
                reason = "historical_empty"
            else:
                reason = "both_empty"
            counts[reason] += 1
            gap = _gap(ts[i] - last[u] if u in last else None)
            novelty = "return" if dst[i] in prior else "explore"
            activity = "0" if not prior else "1-9" if len(prior) < 10 else "10+"
            for key, label in (("gap", gap), ("novelty", novelty), ("prior_unique_destinations", activity)):
                strata[key][label][reason] += 1

        # Commit every positive, including excluded events, only after all draws.
        for i in range(start, end):
            u, v = src[i], dst[i]
            if v not in seen:
                seen.add(v)
                universe.append(v)
            if v not in visited[u]:
                visited[u].add(v)
                history[u].append(v)
            last[u] = ts[i]
        start = end

    version = "strict-prior-shared-mask-v1"
    stream = sha256()
    for array, dtype in ((src, "<i8"), (dst, "<i8"), (ts, "<f8")):
        stream.update(array.astype(dtype, copy=False).tobytes())
    metadata = {
        "version": version,
        "policy": policy,
        "seed": int(seed),
        "epoch": int(epoch),
        "stream_sha256": stream.hexdigest(),
        "mask_sha256": sha256(mask.tobytes()).hexdigest(),
        "policy_sha256": sha256(f"{version}:{policy}:PCG64".encode()).hexdigest(),
        "schedule_sha256": sha256(negatives.astype("<i8", copy=False).tobytes()).hexdigest(),
        "total": len(src),
        "eligible": counts["eligible"],
        "train_loss": dict(counts),
        "train_distinct_sources": len(last),
        "train_eligible_distinct_sources": len(retained_sources),
    }
    for key, groups in strata.items():
        metadata[f"train_loss_by_{key}"] = {
            label: {**group, "retained_fraction": group["eligible"] / sum(group.values())}
            for label, group in groups.items()
        }
    return SamplingSchedule(mask, negatives, metadata)
