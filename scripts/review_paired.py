"""Matched Amazon comparison from compact twice-rank arrays."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.phase_three import DATA, OUT, review_runs, events, require, sha256_file
from scripts.study_analysis import contrasts


def summarize(users, cells):
    _, ids = np.unique(users, return_inverse=True)
    sizes = np.bincount(ids)
    n = len(sizes)
    means = cells.mean(1)
    totals = np.zeros((n,len(cells)))
    np.add.at(totals,ids,means.T)
    stats = np.column_stack([sizes, totals, totals/sizes[:,None]])
    rng = np.random.default_rng(2026)
    draws = np.empty((10000,stats.shape[1]))
    for start in range(0,10000,25):
        sample = rng.integers(n,size=(25,n))+np.arange(25)[:,None]*n
        counts = np.bincount(sample.ravel(),minlength=25*n).reshape(25,n)
        draws[start:start+25] = counts.astype(float) @ stats
    k = len(cells)
    for weight, w, boot in [('event',np.ones(len(users)),draws[:,1:k+1]/draws[:,:1]),
                            ('user',1/sizes[ids],draws[:,k+1:]/n)]:
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        yield weight, np.average(cells,axis=2,weights=w), lo,hi


def main():
    table=review_runs()
    path=Path("reports/review/paired-ranks.npz")
    z=np.load(path)
    require(np.array_equal(z["jobs"],table.job),"Job mismatch")
    d=pd.read_pickle(DATA/"datasets/tgbl_review/ml_tgbl-review.pkl")
    start=4144621
    u,v,t=(d[k].to_numpy(dtype=np.int64) for k in ("u","i","ts"))
    digest = hashlib.sha256()
    for field, arr in [('src',u[start:]), ('dst',v[start:]+352637), ('t',t[start:])]:
        digest.update(str((field,arr.dtype.str,arr.shape)).encode())
        digest.update(arr.tobytes())
    seq=pd.DataFrame(events(u,v,t,start),columns=["user","repeat","old","n","recent","freq","popular"])
    keep=seq.n.to_numpy()>0
    repeat=seq.repeat.to_numpy()
    first=d.groupby(["u","i"],sort=False).ts.transform("min").to_numpy()
    require(np.array_equal(first[start:]<t[start:],repeat),"Labels disagree")
    require((len(seq),keep.sum(),repeat[keep].sum())==(728919,686754,1194),"Population mismatch")
    block=np.empty((2,4,3,len(seq)))
    for row in table.itertuples():
        folder = DATA/"runs/tgbl-review"/("tgat" if row.cell in "AC" else "tgat_no_enc")
        m = json.loads((folder/f"seed{row.seed}"/str(row.job)/"metrics.json").read_text())
        require(m["dataset_identity"]["splits"]["test"]["sha256"]==digest.hexdigest(),"Test rows differ")
        name=row.cell+str(row.seed)
        a=z[name]
        require(a.shape==(2,len(seq)) and a[0].all() and np.array_equal(a[1]>0,keep),name)
        scores=np.divide(2.,a,out=np.zeros_like(a,dtype=float),where=a>0)
        require(np.allclose([scores[0].mean(),scores[0,keep].mean(),scores[1,keep].mean()],
                            [row.official,row.matched,row.online],atol=.000051,rtol=0),name)
        block[:,"ABCD".index(row.cell),row.seed]=scores
    print(table.groupby("cell")[["official","matched","online"]].mean(),flush=True)
    known = d.groupby("i",sort=False).ts.transform("min").to_numpy()[start:] < t[start:]
    for flag in (True,False):
        idx = keep & ~repeat & (known==flag)
        print("Previously observed",flag,idx.sum(),block[:,:, :,idx].mean(axis=(2,3)),flush=True)
    rows=[]
    for label,flag in [('return',True),('discovery',False)]:
        idx=keep & (repeat==flag)
        users=u[start:][idx]
        off,on=(a[:,:,idx] for a in block)
        effects={}
        for protocol,scores in [('official',off),('online',on),('change',on-off)]:
            for key,val in {**dict(zip("ABCD",scores)),**contrasts(scores)}.items():
                effects[protocol,key]=val
        for j,c in [(0,'A'),(2,'C')]:
            effects['online',c+'-recency']=on[j]-seq.recent.to_numpy()[idx]
        for weight,points,lo,hi in summarize(users,np.stack(list(effects.values()))):
            for i,(protocol,metric) in enumerate(effects):
                rows.append(dict(outcome=label,events=len(users),users=len(np.unique(users)),
                                 weight=weight,protocol=protocol,metric=metric,mean=points[i].mean(),
                                 low=lo[i],high=hi[i],seed0=points[i,0],seed1=points[i,1],seed2=points[i,2]))
        print(pd.DataFrame(rows).query("outcome==@label and (metric=='C-A' or (weight=='event' and metric in ['A','C','interaction','A-recency','C-recency']))").round(6).to_string(index=False),flush=True)
    pd.DataFrame(rows).to_csv(OUT/"review-paired.csv",index=False,float_format="%.9f")
    table.to_csv(OUT/"reviews.csv",index=False)
    print(sha256_file(path))


if __name__=="__main__":
    main()
