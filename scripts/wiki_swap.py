"""Ten-choice swap on verified Wikipedia scores. No fitting or new predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.catalog_pilot import DATA, load, build, replay, history_rows, require
from scripts.review_paired import summarize, OUT, sha256_file

CACHE = Path("reports/swap")


def draw(same, opposite, repeat, i, j):
    """Positions of four shared, five replacement and five opposite rivals."""
    def take(pool, k, group):
        return np.random.default_rng([16, i, j, group]).choice(pool, k, replace=False)
    group = int(not repeat)
    shared = take(same, 4, group)
    rest = same[~np.isin(same, shared)]
    extra = np.random.default_rng([2026, i, j, group]).choice(rest, 5, replace=False)
    return np.r_[shared, extra, take(opposite, 5, 1-group)]


def metrics(p, repeat):
    # model, seed, draw, rival. Penalties count ties as one half.
    shared = p[..., :4].sum(-1) / 2
    replaced = p[..., 4:9].sum(-1) / 2
    other = p[..., 9:].sum(-1) / 2
    same = 1 / (1 + shared + replaced)
    mixed = 1 / (1 + shared + other)
    shortcut = 1 / (1 + shared + 5 * repeat)
    def gap(x):
        return x[1] - x[0]
    return {k: v.mean(-1) for k, v in {
        'A_same': same[0], 'C_same': same[1], 'gap_same': gap(same),
        'A_mixed': mixed[0], 'C_mixed': mixed[1], 'gap_mixed': gap(mixed),
        'change': gap(mixed) - gap(same), 'gap_other_above': gap(other),
        'A_new_first': shortcut[0], 'C_minus_A_new_first': mixed[1]-shortcut[0],
        'gap_shared_five': gap(1/(1+shared)), 'C_shared_five': 1/(1+shared[1]),
        'popularity_mixed': mixed[2], 'C_minus_popularity': mixed[1]-mixed[2],
    }.items()}


def run(lists, penalties):
    df = pd.read_pickle(DATA / "datasets/tgbl_wiki/ml_tgbl-wiki.pkl")
    u, v, t = (df[k].to_numpy(dtype=int) for k in ("u", "i", "ts"))
    start = len(df)-len(lists["event"])
    official = lists["official"]
    rows, positions, values = [], [], []
    for i, h, counts, blocked in history_rows(u,v,t,start,set(lists["event"])):
        dst = v[start+i]
        repeat = dst in h
        old = sorted(h.keys()-blocked, key=lambda x: (-h[x],x))[:999]
        if len(old) < (9 if repeat else 5):
            continue
        new = np.flatnonzero(counts)
        new = new[~np.isin(new, list(h.keys() | blocked))]
        same, opposite = (np.array(old), new) if repeat else (new, np.array(old))
        if len(same)<9 or len(opposite)<5:
            continue
        ids = np.stack([draw(same, opposite, repeat, i, j) for j in range(20)])
        require((np.diff(np.sort(ids),axis=1)>0).all(), "Duplicate rival")
        loc = np.full(len(counts), -1)
        pool = official[i,:lists["count"][i]]
        loc[pool] = np.arange(len(pool))
        require((loc[ids]>=0).all(), "Missing scores")
        p = penalties[[0,1,2,6,7,8,15,15,15],i][:,loc[ids]].reshape(3,3,20,14)
        values.append(metrics(p, repeat))
        rows.append((i,u[start+i],repeat,counts[dst]>0))
        positions.append(ids)
    meta = pd.DataFrame(rows,columns=['event','user','repeat','known'])
    ids = np.stack(positions)
    orders = np.array([[np.random.default_rng([150,i,j]).permutation(10)
                        for j in range(20)] for i in meta.event])
    answer = np.broadcast_to(v[start+meta.event.to_numpy(),None,None], ids.shape[:2]+(1,))
    def slots(rivals):
        return np.take_along_axis(np.concatenate([answer,rivals],axis=-1), orders,axis=-1)
    path = CACHE/'draws.npz'
    np.savez_compressed(path,event=meta.event,same=slots(ids[:,:,:9]),
                        mixed=slots(ids[:,:,[0,1,2,3,9,10,11,12,13]]))
    print(sha256_file(path),np.bincount(np.argmax(orders==0,axis=-1).ravel()))
    cells = np.stack([list(x.values()) for x in values],axis=-1)
    out = []
    for repeat, expected in [(False,874),(True,3356)]:
        mask = meta.repeat == repeat
        require(mask.sum()==expected, "Unexpected coverage")
        for cohort,idx in [('all',mask),('known',mask & meta.known)]:
            users = meta.user[idx].to_numpy()
            for weight,points,lo,hi in summarize(users,cells[:,:,idx]):
                for k,metric in enumerate(values[0]):
                    out.append(dict(outcome='return' if repeat else 'discovery',
                                    cohort=cohort, events=len(users),users=len(set(users)),
                                    weight=weight,metric=metric,mean=points[k].mean(),
                                    low=lo[k],high=hi[k],seed0=points[k,0],
                                    seed1=points[k,1],seed2=points[k,2]))
    pd.DataFrame(out).to_csv(OUT/'wiki-swap.csv',index=False,float_format='%.7f')


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    info,scores,runs = load(DATA)
    require(pd.DataFrame(runs).equals(pd.read_csv("docs/dissertation/phase-2/inputs.csv")),
            "Input drift")
    lists,baseline = build(DATA,info,np.arange(len(info)),CACHE)
    penalties,_ = replay(DATA,scores,lists,baseline,CACHE)
    run(lists,penalties)
