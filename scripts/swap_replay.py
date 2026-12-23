"""Check saved TGAT checkpoints against strict-prior ranks before new scoring."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset
from src.TGB_TPNet.utils.tgb_paths import tgb_root
from models.tgat.model import TGATModel
from scripts.fetch_swap import selected
from scripts.provenance import fingerprint_temporal_data
from scripts.wiki_candidates import history_rows, compare, rr, require, sha256_file

ROOT = Path("reports/swap")
GPU = os.environ.get('SWAP_GPU') == '1'
DATA = Path.home()/'dyngrapheval-data' if GPU else Path('data')
os.environ['TGAT_RECENT_INDEX'] = '1'


def setup(name):
    dataset = 'tgbl-'+name
    ds = PyGLinkPropPredDataset(name=dataset,root=tgb_root(str((DATA/'datasets').resolve())))
    d = ds.get_TemporalData()
    if name=='uci':
        d.msg = torch.zeros((len(d),1))
    else:
        d.dst = d.dst + int(d.src.max()) + 1
    parts = [d[m] for m in (ds.train_mask,ds.val_mask,ds.test_mask)]
    identity = fingerprint_temporal_data(*zip(['train','validation','test'],parts),dataset_name=dataset)
    paths = {}
    for folder,seed,h in selected():
        if not folder.startswith(dataset+'/'):
            continue
        root = (DATA/'runs' if GPU else ROOT/'weights')/folder
        m = json.loads((root/'metrics.json').read_text())
        path = root/'checkpoint.pkl'
        require(sha256_file(path)==m['checkpoint_sha256'] and
                identity['processed_fingerprint']==m['dataset_identity']['processed_fingerprint']
                and m['tgat_scoring']=='joint' and m['actual_seed']==seed and
                m['training_negative_policy']==('historical' if h else 'nonhistorical_random'),folder)
        paths['AC'[h]+str(seed)] = path
    print('Verified stream and weights',dataset,flush=True)
    model = TGATModel(checkpoint_path=str(paths['A0']),num_nodes=int(max(d.src.max(),d.dst.max()))+1,
                      msg_dim=d.msg.shape[1], train_data=parts[0],val_data=parts[1],
                      test_data=parts[2],device=torch.device('cuda' if GPU else 'cpu'))
    model.warmup()
    model.backbone.eval()
    model.link_predictor.eval()
    require(model.scoring_mode=='joint','Expected joint scoring')
    return model,paths,(d.src.numpy(),d.dst.numpy(),d.t.numpy()),len(parts[2])


def references(name):
    if name=='uci':
        df = pd.read_csv('reports/uci/ranks.csv.gz')
        return {k:g.sort_values('event').online.to_numpy() for k,g in df.groupby('cell')}
    with np.load('reports/review/paired-ranks.npz') as z:
        return {c+str(i):2./np.where(z[c+str(i)][1]>0,z[c+str(i)][1].astype(float),np.nan)
                for c in 'AC' for i in range(3)}


@torch.inference_mode()
def replay(name,model,paths,stream,n):
    if GPU:
        ref = pd.read_csv(ROOT/(name+'-replay.csv'),float_precision='round_trip')
        refs = ref.pivot(index='event',columns='cell',values='saved')
        idx = refs.index.to_numpy()
    else:
        refs = references(name)
        idx = np.random.default_rng(2026).choice(np.flatnonzero(np.isfinite(refs['A0'])),100,replace=False)
    u,v,t = stream
    start = len(u)-n
    checks = []
    for i,h,counts,blocked in history_rows(u,v,t,start,set(idx)):
        old = [x for x in reversed(h) if x not in blocked][:999]
        require(len(old)>0,'Empty history')
        checks.append((i,np.array(old)+1))
    require(len(checks)==100,'Replay coverage')
    rows = []
    for key,path in paths.items():
        model.load_checkpoint(str(path))
        for i,pool in checks:
            j = start+i
            pos,neg = model._score_query(u[j]+1,v[j]+1,float(t[j]),pool)
            rows.append((key,i,refs[key][i],rr(compare(pos,neg))))
    df = pd.DataFrame(rows,columns=['cell','event','saved','local'])
    df.to_csv(ROOT/(name+('-gpu.csv' if GPU else '-replay.csv')),index=False)
    errors = df[~np.isclose(df.saved,df.local,rtol=0,atol=1e-10)]
    print(name,len(errors),'mismatches of',len(df),errors.head(),flush=True)
    require(errors.empty,'Investigate replay differences')


@torch.inference_mode()
def pilot(name,model,paths,stream,n):
    """Smoke test the exact shared draws on eligible replay rows only."""
    from scripts.wiki_swap import draw
    u,v,t = stream
    start = len(u)-n
    idx = set(pd.read_csv(ROOT/(name+'-replay.csv')).event)
    penalties,events,lists = [],[],[]
    for i,h,counts,blocked in history_rows(u,v,t,start,idx):
        j = start+i
        repeat = v[j] in h
        old = np.array(sorted(h.keys()-blocked,key=lambda x: (-h[x],x))[:999])
        if len(old)<(9 if repeat else 5):
            continue
        new = np.flatnonzero(counts)
        new = new[~np.isin(new,list(h.keys() | blocked))]
        same,opp = (old,new) if repeat else (new,old)
        if len(same)<9 or len(opp)<5:
            continue
        events.append(i)
        lists.append(np.stack([draw(same,opp,repeat,i,k) for k in range(20)]))
    require(len(events)>0,'No eligible pilot events')
    for key,path in paths.items():
        model.load_checkpoint(str(path))
        result = []
        for i,ids in zip(events,lists):
            j = start+i
            pool,inverse = np.unique(ids.ravel(),return_inverse=True)
            require(v[j] not in pool,'Answer leaked')
            pos,neg = model._score_query(u[j]+1,v[j]+1,float(t[j]),pool+1)
            require(np.isfinite(pos) and np.isfinite(neg).all(),'Invalid scores')
            result.append(compare(pos,neg)[inverse].reshape(ids.shape))
        penalties.append(result)
    np.savez_compressed(ROOT/(name+'-pilot.npz'),events=events,ids=lists,
                        cells=list(paths),penalties=penalties)
    print('PILOT PASS',name,len(events),'eligible events, 20 draws, 6 checkpoints')


if __name__=='__main__':
    torch.set_num_threads(2)
    name = sys.argv[1]
    args = setup(name)
    replay(name,*args)
    pilot(name,*args)
