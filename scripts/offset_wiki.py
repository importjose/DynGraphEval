"""Recover mixed-list score margins from archived Wikipedia logits."""
from contextlib import closing
import json
import sqlite3
import numpy as np
import pandas as pd
from scripts.offset_study import DATA, OUT, curve, require
from scripts.wiki_candidates import cache_path, ScoreCache


def main():
    folder=OUT/'wiki/test'
    folder.mkdir(parents=True,exist_ok=True)
    with np.load('reports/swap/candidates.npz') as z:
        src,dst,t,official,count=[z[k] for k in ('src','dst','timestamp','official','count')]
    with np.load('reports/swap/draws.npz') as z:
        events,mixed,same=[z[k] for k in ('event','mixed','same')]
    d=pd.read_pickle(DATA/'datasets/tgbl_wiki/ml_tgbl-wiki.pkl')
    prior=d.groupby(['u','i']).ts.transform('min').to_numpy()[-len(src):]
    known=d.groupby('i').ts.transform('min').to_numpy()[-len(src):]<t
    repeat=prior[events]<t[events]
    answer=dst[events,None,None]
    shared=(mixed[...,None]==same[:,:,None,:]).any(-1)
    require((shared.sum(-1)==5).all() and ((mixed==answer).sum(-1)==1).all(),'Invalid lists')
    ids=np.concatenate([mixed[shared & (mixed!=answer)].reshape(-1,20,4),
                        mixed[~shared].reshape(-1,20,5)],axis=-1)
    keys=[]
    positions=np.empty_like(ids)
    width=int(official.max())+1
    for r,i in enumerate(events):
        pages=official[i,:count[i]]
        keys.append(ScoreCache.key(src[i]+1,dst[i]+1,t[i],pages+1))
        loc=np.full(width,-1)
        loc[pages]=np.arange(len(pages))+1
        positions[r]=loc[ids[r]]
    require(positions.min()>0,'Missing candidates')
    reference=pd.read_csv('docs/dissertation/phase-3/wiki-swap.csv')
    for row in pd.read_csv('docs/dissertation/phase-2/inputs.csv').itertuples():
        path=DATA/row.path
        cache=cache_path(path,json.loads(path.read_text()),DATA)
        margin=np.empty(ids.shape)
        with closing(sqlite3.connect(cache.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            meta=json.loads(db.execute('SELECT identity FROM metadata WHERE id=1').fetchone()[0])
            require(meta['weights']==row.checkpoint,row.run)
            for r,key in enumerate(keys):
                raw=db.execute('SELECT scores FROM scores WHERE key=?',(key,)).fetchone()[0]
                values=np.frombuffer(raw,dtype='<f4').astype(float)
                margin[r]=values[0]-values[positions[r]]
        scores=np.empty((len(events),10))
        for g in [0,1]:
            mask=repeat==g
            scores[mask]=curve(margin[mask],g)
            if row.run[0] in 'AC':
                ref=reference.query("weight=='event' and cohort=='all'")
                ref=ref[(ref.outcome==['discovery','return'][g]) & (ref.metric==row.run[0]+'_mixed')]
                np.testing.assert_allclose(scores[mask,0].mean(),ref['seed'+row.run[1]].item(),atol=6e-8)
        keep=known[events]
        np.savez_compressed(folder/(row.run+'.npz'),events=events[keep],repeat=repeat[keep],
                            src=src[events[keep]],scores=scores[keep])
        print(row.run,keep.sum(),flush=True)


if __name__=='__main__':
    main()
