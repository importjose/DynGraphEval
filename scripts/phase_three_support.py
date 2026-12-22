"""Screen TGB Coin v2 and Comment on validation and report strict-prior candidate support."""
from collections import defaultdict
from itertools import groupby
import csv
import struct
import zlib

import numpy as np
import pandas as pd

from scripts.phase_three import DATA, OUT, require, sha256_file

MEMBERS = {"coin": b"tgbl-coin_edgelist_v2.csv", "comment": b"tgbl-comment_edgelist.csv"}


def decode(path):
    """Validate and inflate only the edge CSV from the partial ZIP."""
    with path.open("rb") as src:
        head = src.read(30)
        crc, size, raw, name_len, extra = struct.unpack_from("<IIIHH", head, 14)
        require(head[:4] == b"PK\x03\x04" and head[8:10] == b"\x08\0" and
                src.read(name_len) == MEMBERS[path.stem], "Unexpected archive")
        src.read(extra)
        require(src.tell()+size == path.stat().st_size, "Partial member")
        dest = path.with_suffix(".csv")
        decoder = zlib.decompressobj(-15)
        checksum = 0
        with dest.open("wb") as target:
            while chunk := src.read(2**20):
                block = decoder.decompress(chunk)
                checksum = zlib.crc32(block, checksum)
                target.write(block)
        require(decoder.eof and dest.stat().st_size == raw and checksum == crc, "Corrupt CSV")
    return dest


def read_coin(path):
    ids = {}
    with path.open(newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            yield (int(row[0]), ids.setdefault(row[1], len(ids)), ids.setdefault(row[2], len(ids)))


def support(u, v, t, start, stop):
    """Return event masks for repeat, five-way within group, and 5+5."""
    known = defaultdict(set)
    global_seen = set()
    for i in range(start):
        known[u[i]].add(v[i])
        global_seen.add(v[i])
    for _, group in groupby(range(start, stop), t.__getitem__):
        ids = list(group)
        blocked = defaultdict(set)
        for i in ids:
            blocked[u[i]].add(v[i])
        counts = {}
        for user, answers in blocked.items():
            h = known[user]
            familiar = len(h) - sum(a in h for a in answers)
            unfamiliar = len(global_seen)-len(h)-sum(a in global_seen and a not in h for a in answers)
            counts[user] = familiar, unfamiliar
        for i in ids:
            old, new = counts[u[i]]
            repeat = v[i] in known[u[i]]
            yield repeat, (old if repeat else new) >= 4, old + int(repeat) >= 5 and new + int(not repeat) >= 5
        for i in ids:
            known[u[i]].add(v[i])
            global_seen.add(v[i])


def main(datasets=("review", "wiki", "coin", "comment", "uci")):
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "support.csv"
    results = []
    if output.exists():
        old = pd.read_csv(output, float_precision="round_trip")
        results = old[~old.dataset.isin(datasets)].to_dict("records")
    for dataset in datasets:
        if dataset in MEMBERS:
            path = DATA / f"phase3/{dataset}.member"
            csvfile = decode(path)
            print(dataset, "member SHA256", sha256_file(path), flush=True)
            if dataset == "coin":
                records = np.fromiter(read_coin(csvfile), dtype=np.dtype("3i8"))
                t, u, v = records.T
            else:
                records = pd.read_csv(csvfile, usecols=[0, 1, 2], dtype=np.int64)
                t, u, v = records.to_numpy().T
        else:
            df = pd.read_pickle(DATA / f"datasets/tgbl_{dataset}/ml_tgbl-{dataset}.pkl")
            t, u, v = (df[k].to_numpy(dtype=np.int64) for k in ("ts", "u", "i"))
        require(np.all(np.diff(t) >= 0), "Unsorted stream")
        start, test = np.searchsorted(t, np.quantile(t, [.70, .85]), side="right")
        step = np.diff(t)
        tick = step[step > 0].min()
        print(dataset, len(t), start, test, tick, flush=True)
        flags = np.fromiter(support(u, v, t, start, len(t)), dtype=np.dtype("3?"))
        for split, sl in [("validation", slice(start, test)), ("test", slice(test, len(t)))]:
            split_flags = flags[sl.start-start:sl.stop-start]
            users = u[sl]
            for label in (False, True):
                group = split_flags[:, 0] == label
                within = group & split_flags[:, 1]
                mixed = group & split_flags[:, 2]
                results.append(dict(dataset=dataset, split=split, repeat=label, min_step=tick,
                                    train=start, events=len(group), outcomes=group.sum(),
                                    share=group.mean(), sources=len(np.unique(users[group])),
                                    within=within.sum(), within_sources=len(np.unique(users[within])),
                                    combined=mixed.sum(), combined_sources=len(np.unique(users[mixed]))))
        pd.DataFrame(results).to_csv(output, index=False)


if __name__ == "__main__":
    main()
