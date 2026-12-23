"""Full ten-choice TGAT experiment. Each shard reads the full prior history."""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.swap_replay import ROOT, setup, replay, history_rows, compare, require, sha256_file


def skip(indices, excluded):
    """Lift indices into the sorted pool with excluded positions put back."""
    cuts = excluded - np.arange(len(excluded))
    return indices + np.searchsorted(cuts, indices, side="right")


def choices(old, visible, excluded, repeat, i):
    """Equivalent to wiki_swap.draw without copying the entire catalog per draw."""
    sizes = [len(old), len(visible)-len(excluded)]
    group = int(not repeat)
    same, other = sizes[group], sizes[1-group]
    require(same >= 9 and other >= 5, "Insufficient options")
    ids = np.empty((20,14), dtype=np.int64)
    for k,row in enumerate(ids):
        row[:4] = np.random.default_rng([16,i,k,group]).choice(same,4,replace=False)
        extra = np.random.default_rng([2026,i,k,group]).choice(same-4,5,replace=False)
        row[4:9] = skip(extra, np.sort(row[:4]))
        row[9:] = np.random.default_rng([16,i,k,1-group]).choice(other,5,replace=False)
    familiar, new = (ids[:,:9],ids[:,9:]) if repeat else (ids[:,9:],ids[:,:9])
    familiar[:] = old[familiar]
    new[:] = visible[skip(new,excluded)]
    require(np.all(np.diff(np.sort(ids),axis=1)>0),"Duplicate candidate")
    return ids


def candidates(stream,n,selection):
    u,v,t = stream
    start = len(u)-n
    last = None
    for i,h,counts,blocked in history_rows(u,v,t,start,selection):
        j = start+i
        repeat = v[j] in h
        old = sorted(h.keys()-blocked,key=lambda x: (-h[x],x))[:999]
        if len(old)<(9 if repeat else 5):
            continue
        if t[j]!=last:
            visible = np.flatnonzero(counts)
            last = t[j]
        removed = sorted(x for x in h.keys() | blocked if counts[x])
        excluded = np.searchsorted(visible,removed)
        if len(visible)-len(removed)<(5 if repeat else 9):
            continue
        ids = choices(np.array(old),visible,excluded,repeat,i)
        require(not blocked.intersection(ids.ravel()),"Simultaneous positive")
        yield i,repeat,counts[v[j]]>0,ids,compare(counts[v[j]],counts[ids])


@torch.inference_mode()
def save_chunk(path,rows,model,paths,stream,n):
    events,repeat,known,ids,pop = map(np.asarray,zip(*rows))
    u,v,t = stream
    js = events + len(u)-n
    pools = [np.unique(a.ravel(),return_inverse=True) for a in ids]
    penalties = np.empty((len(paths),*ids.shape),dtype=np.uint8)
    for m,checkpoint in enumerate(paths.values()):
        model.load_checkpoint(str(checkpoint))
        for r,(pool,index) in enumerate(pools):
            j = js[r]
            pos,neg = model._score_query(u[j]+1,v[j]+1,float(t[j]),pool+1)
            require(np.isfinite(pos) and np.isfinite(neg).all(),"Invalid score")
            penalties[m,r] = compare(pos,neg)[index].reshape(20,14)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,events=events,src=u[js],dst=v[js],ts=t[js],repeat=repeat,
                        known=known,ids=ids.astype(np.int32),popularity=pop,
                        cells=list(paths),penalties=penalties)
    tmp.replace(path)
    print(path,len(rows),sha256_file(path),flush=True)


def main(name):
    torch.set_num_threads(2)
    args = setup(name)
    model,paths,stream,n = args
    shard = int(os.getenv("SLURM_ARRAY_TASK_ID","0"))
    total = 4 if name=="review" else 1
    require(0<=shard<total,"Invalid shard")
    folder = ROOT/f"{name}-{shard}"
    folder.mkdir(exist_ok=True)
    # Keep replay CSVs separate across array workers.
    replay(name,*args,output=folder/"replay.csv")
    pilot = Path(os.environ["SWAP_PILOT"])/f"{name}-pilot.npz"
    with np.load(pilot) as ref:
        sample = list(candidates(stream,n,set(ref["events"])))
        np.testing.assert_array_equal([r[0] for r in sample],ref["events"])
        np.testing.assert_array_equal([r[3] for r in sample],ref["ids"])
        check = folder/"pilot-check.npz"
        save_chunk(check,sample,*args)
        with np.load(check) as got:
            for key in ("cells","penalties"):
                np.testing.assert_array_equal(got[key],ref[key])
    print("Pilot lists and ranks reproduced")
    lo,hi = n*shard//total,n*(shard+1)//total
    print("Range",lo,hi,"numpy",np.__version__,"torch",torch.__version__)
    rows = []
    count = returns = 0
    digest = hashlib.sha256()
    for row in candidates(stream,n,range(lo,hi)):
        rows.append(row)
        count += 1
        returns += int(row[1])
        if len(rows)==1024:
            path = folder/f"{count:07}.npz"
            save_chunk(path,rows,*args)
            digest.update(sha256_file(path).encode())
            rows = []
    if rows:
        path = folder/f"{count:07}.npz"
        save_chunk(path,rows,*args)
        digest.update(sha256_file(path).encode())
    require(count>0,"Empty shard")
    if name=="uci":
        require((count-returns,returns)==(2182,5435),"Coverage mismatch")
    print("FULL PASS",name,shard,"discoveries",count-returns,"returns",returns,digest.hexdigest())


if __name__=="__main__":
    main(sys.argv[1])
