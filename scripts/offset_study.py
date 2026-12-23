"""Exploratory group-score offsets on the paired mixed lists."""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scripts.swap_full import candidates
from scripts.swap_replay import TGATModel, PyGLinkPropPredDataset, tgb_root, require, sha256_file

GRID = np.array([0,.01,.025,.05,.1,.2,.4,.8,1.6,3.2])
OUT = Path("reports/offset")
DATA = Path("data").resolve()


def curve(margins,repeat):
    # Positive score minus each rival, first four same group, next five opposite.
    s = np.asarray(margins,dtype=float)
    require(s.shape[-1]==9 and np.isfinite(s).all(),"Invalid margins")
    def above(x):
        return ((x<0)+.5*(x==0)).sum(-1)
    within = above(s[...,:4])
    return np.stack([(1/(1+within+above(s[...,4:]+(-d if repeat else d)))).mean(-1)
                     for d in GRID],axis=-1)


def choose(new,ret):
    return int(np.argmax(np.where(ret>=ret[0]-.01,new,-np.inf)))


def wiki():
    ds = PyGLinkPropPredDataset(name='tgbl-wiki',root=tgb_root(DATA/'datasets'))
    d = ds.get_TemporalData()
    parts = [d[m] for m in (ds.train_mask,ds.val_mask,ds.test_mask)]
    model = TGATModel(checkpoint_path=None,num_nodes=int(max(d.src.max(),d.dst.max()))+1,
                      msg_dim=d.msg.shape[1],train_data=parts[0],val_data=parts[1],
                      test_data=parts[2],device=torch.device('cpu'))
    model.warmup()
    model.backbone.eval()
    model.link_predictor.eval()
    paths = {}
    for row in pd.read_csv('docs/dissertation/phase-2/inputs.csv').itertuples():
        m=json.loads((DATA/row.path).read_text())
        p=Path(m['checkpoint_path'])
        require(sha256_file(p)==row.checkpoint==m['checkpoint_sha256'],row.run)
        paths[row.run]=p
    return model,paths,(d.src.numpy(),d.dst.numpy(),d.t.numpy()),len(parts[2])


def panel(stream,n,limit):
    # Reservoir sample within outcomes, before looking at any model scores.
    rng=np.random.default_rng(2026)
    selected=[[],[]]
    seen=[0,0]
    for row in candidates(stream,n,range(n)):
        if not row[2]:
            continue
        g=int(row[1])
        seen[g]+=1
        if len(selected[g])<limit:
            selected[g].append(row)
        else:
            k=rng.integers(seen[g])
            if k<limit:
                selected[g][k]=row
    print("Eligible",seen,flush=True)
    return sorted(selected[0]+selected[1],key=lambda r:r[0])


@torch.inference_mode()
def score(model,paths,stream,n,rows,folder,cells):
    folder.mkdir(parents=True,exist_ok=True)
    u,v,t=stream
    events=np.array([r[0] for r in rows])
    repeat=np.array([r[1] for r in rows])
    js=len(u)-n+events
    pools=[np.unique(r[3].ravel(),return_inverse=True) for r in rows]
    for key,path in paths.items():
        if key[0] not in cells:
            continue
        model.load_checkpoint(str(path))
        hook=None
        if key[0] in 'BD':
            hook=model.backbone.time_encoder.register_forward_hook(lambda m,a,out: torch.zeros_like(out))
        try:
            scores=[]
            for j,flag,(pool,idx) in zip(js,repeat,pools):
                pos,neg=model._score_query(u[j]+1,v[j]+1,float(t[j]),pool+1)
                rivals=neg[idx].reshape(20,14)[:,[0,1,2,3,9,10,11,12,13]]
                scores.append(curve(pos-rivals.astype(float),flag))
            np.savez_compressed(folder/(key+'.npz'),events=events,repeat=repeat,src=u[js],scores=scores)
            print(folder,key,len(scores),flush=True)
        finally:
            if hook is not None:
                hook.remove()


def validation(name,args,limit=128):
    model,paths,stream,n=args
    val=len(model.val_data)
    history=tuple(x[:-n] for x in stream)
    rows=panel(history,val,limit)
    score(model,paths,history,val,rows,OUT/name/'val','AB')


if __name__=='__main__':
    os.environ['TGAT_SCORING']='legacy'
    torch.set_num_threads(2)
    validation('wiki',wiki())
