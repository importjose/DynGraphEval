"""Paired source bootstrap from verified full-swap summaries."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from scripts.fetch_swap_results import EXPECTED


def bootstrap(counts, totals, draws=10000):
    n = len(counts)
    means = totals.mean(axis=-1)
    stats = np.column_stack((counts,means,means/counts[:,None]))
    rng = np.random.default_rng(2026)
    sums = np.empty((draws,stats.shape[1]))
    for start in range(0,draws,25):
        b = min(draws-start,25)
        sample = rng.integers(n,size=(b,n)) + np.arange(b)[:,None]*n
        weights = np.bincount(sample.ravel(),minlength=b*n).reshape(b,n)
        sums[start:start+b] = weights.astype(float) @ stats
    k = means.shape[1]
    for weight,point,reps in [
        ('event',totals.sum(0)/counts.sum(),sums[:,1:k+1]/sums[:,:1]),
        ('user',(totals/counts[:,None,None]).mean(0),sums[:,k+1:]/n)]:
        yield weight,point,*np.quantile(reps,[.025,.975],axis=0)


def analyze(z,name):
    labels,sizes,sums,keys = [z[name+'_'+k] for k in ['labels','sizes','sums','keys']]
    if not np.isfinite(sums).all() or not (sizes>0).all():
        raise ValueError('Corrupt summary')
    metrics = dict(zip(keys,sums.transpose(1,0,2)))
    for condition in ['same','mixed']:
        np.testing.assert_allclose(metrics['gap_'+condition],
            metrics['C_'+condition]-metrics['A_'+condition],atol=1e-10)
    np.testing.assert_allclose(metrics['change'],metrics['gap_mixed']-metrics['gap_same'],atol=1e-10)
    rows = []
    for repeat in (0,1):
        mask = labels[:,0]==repeat
        if sizes[mask].sum()!=EXPECTED[name][2+repeat]:
            raise ValueError('Coverage mismatch')
        for cohort in ('all','known'):
            idx = mask & ((cohort=='all') | (labels[:,1]==1))
            users,ids = np.unique(labels[idx,2],return_inverse=True)
            counts = np.bincount(ids,weights=sizes[idx])
            totals = np.zeros((len(users),len(keys),3))
            np.add.at(totals,ids,sums[idx])
            print(name,repeat,cohort,int(counts.sum()),len(users),flush=True)
            for weight,point,low,high in bootstrap(counts,totals):
                for k,metric in enumerate(keys):
                    rows.append(dict(outcome='return' if repeat else 'discovery',cohort=cohort,
                        events=int(counts.sum()),users=len(users),weight=weight,metric=metric,
                        mean=point[k].mean(),low=low[k],high=high[k],
                        seed0=point[k,0],seed1=point[k,1],seed2=point[k,2]))
    return pd.DataFrame(rows)


if __name__=='__main__':
    with np.load(sys.argv[1]) as z:
        for name in EXPECTED:
            analyze(z,name).to_csv(Path('docs/dissertation/phase-3')/(name+'-swap.csv'),
                                   index=False,float_format='%.7f')
