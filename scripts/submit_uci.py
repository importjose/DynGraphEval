"""Use the Phase 3 TGAT launcher with the official tgbl-uci split and IDs."""
import hashlib
import subprocess

from scripts.submit_comment import main

HASHES = {
    "edgelist.csv": "6d96b0f87c74f16aa2792052820992ae293dcc8c80c0e7fbcbccc3caa1530095",
    "val_ns.pkl": "1256efcdd6cb4cf799749656172f76fc3323c1d922f11ad48453c72863a89a48",
    "test_ns.pkl": "2f5b492f2547adfdb75236e5c1cf3a26e165c7740cfb1295b40c9409d99015a6",
}


def prepare(root):
    import os
    import fcntl
    import pandas as pd
    cache = root / "datasets/tgbl_uci"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache/".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(["bash", "hpc/prefetch.sh", "tgbl-uci"], check=True,
                       env=dict(os.environ, DATA_DIR=str(root)))
        for suffix, digest in HASHES.items():
            with (cache / ("tgbl-uci_"+suffix)).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"Unexpected UCI file: {suffix}")
        df = pd.read_pickle(cache/"ml_tgbl-uci.pkl")
        if len(df) != 59835 or not df.ts.is_monotonic_increasing:
            raise ValueError("Unexpected UCI stream")
        for split, part in [("val", df.iloc[41884:50859]), ("test", df.iloc[50859:])]:
            check_lists(part, pd.read_pickle(cache/f"tgbl-uci_{split}_ns.pkl"))
    print("Verified UCI stream and official alternatives", flush=True)


def check_lists(part, negatives):
    import numpy as np
    positives = part.groupby(["u", "ts"]).i.agg(set).to_dict()
    for u, dst, ts in zip(part.u, part.i, part.ts):
        ids = np.asarray(negatives[u, dst, ts])
        if (len(ids) != 1000 or len(np.unique(ids)) != 1000 or ids.min() < 1901
                or ids.max() > 3798 or positives[u, ts].intersection(ids)):
            raise ValueError(f"Invalid UCI alternatives at {(u, dst, ts)}")


if __name__ == "__main__":
    main("uci")
