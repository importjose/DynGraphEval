"""Extend the pilot replay references to both zero-encoder cells."""
import numpy as np
import pandas as pd
from scripts.swap_replay import ROOT

for name in ['uci','review']:
    df=pd.read_csv(ROOT/(name+'-replay.csv'))
    idx=df.event.unique()
    if name=='uci':
        ranks=pd.read_csv('reports/uci/ranks.csv.gz')
        refs=ranks[ranks.event.isin(idx)][['event','cell','online']].rename(columns={'online':'saved'})
    else:
        with np.load('reports/review/paired-ranks.npz') as z:
            refs=pd.concat([pd.DataFrame(dict(event=idx,cell=c+str(i),
                       saved=2./z[c+str(i)][1,idx].astype(float))) for c in 'ABCD' for i in range(3)])
    assert len(refs)==1200 and np.isfinite(refs.saved).all()
    refs.to_csv(ROOT/(name+'-offset.csv'),index=False)
