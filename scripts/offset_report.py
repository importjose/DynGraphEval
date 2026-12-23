"""Select one global offset per encoder state on validation only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts.offset_study import GRID, choose, OUT, require
from scripts.swap_intervals import bootstrap


def read(folder,cells):
    data={}
    ref=None
    for cell in cells:
        seeds=[]
        for seed in range(3):
            with np.load(folder/f'{cell}{seed}.npz') as z:
                ids=np.column_stack([z['events'],z['src'],z['repeat']])
                if ref is None:
                    ref=ids
                np.testing.assert_array_equal(ref,ids)
                seeds.append(z['scores'])
        data[cell]=np.stack(seeds,axis=1)
    require(len(np.unique(ref[:,0]))==len(ref),'Duplicate events')
    return ref[:,1],ref[:,2].astype(bool),data


def report(name):
    root=OUT/name
    out=Path('docs/dissertation/offset')
    out.mkdir(exist_ok=True,parents=True)
    _,r,val=read(root/'val','AB')
    selected={a:choose(val[a][~r].mean((0,1)),val[a][r].mean((0,1))) for a in 'AB'}
    print('Validation choices',name,{a:float(GRID[i]) for a,i in selected.items()})
    users,repeat,test=read(root/'test','ABCD')
    rows=[]
    trade=[]
    for a,c in [('A','C'),('B','D')]:
        k=selected[a]
        for flag,label in [(False,'discovery'),(True,'return')]:
            mask=repeat==flag
            x=test[a][mask]
            y=test[c][mask,:,0]
            for j,d in enumerate(GRID):
                trade.append(dict(model=a,outcome=label,penalty=d,selected=j==k,
                                  validation=val[a][r==flag,:,j].mean(),test=x[:,:,j].mean()))
            effects={a:x[:,:,0],c:y,'adjusted':x[:,:,k],'gain':x[:,:,k]-x[:,:,0],
                     'vs_retrained':x[:,:,k]-y}
            ids,inv,sizes=np.unique(users[mask],return_inverse=True,return_counts=True)
            totals=np.zeros((len(ids),len(effects),3))
            np.add.at(totals,inv,np.stack(list(effects.values()),axis=1))
            for w,pt,lo,hi in bootstrap(sizes,totals):
                for i,key in enumerate(effects):
                    rows.append(dict(base=a,penalty=GRID[k],outcome=label,events=mask.sum(),
                                     users=len(ids),weight=w,metric=key,mean=pt[i].mean(),
                                     low=lo[i],high=hi[i],seed0=pt[i,0],seed1=pt[i,1],seed2=pt[i,2]))
    df=pd.DataFrame(rows)
    df.to_csv(out/f'{name}.csv',index=False,float_format='%.8f')
    pd.DataFrame(trade).to_csv(out/f'{name}-curve.csv',index=False,float_format='%.8f')
    print(df.query("weight=='event'").round(5).to_string(index=False))


if __name__=='__main__':
    report(sys.argv[1])
