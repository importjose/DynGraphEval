"""Run the validation-offset comparison on Athene with verified TGAT weights."""
import json
import sys

import numpy as np

import torch

from scripts.offset_study import OUT, candidates, score
from scripts.swap_replay import DATA, ROOT, setup, replay, history_rows, sha256_file, require


def sample(stream,n,limit):
    # Select before drawing the lists. Keep all timestamp peers in history_rows.
    u,v,t=stream
    start=len(u)-n
    last=None
    eligible=[[],[]]
    for i,h,counts,blocked in history_rows(u,v,t,start,range(n)):
        j=start+i
        if not counts[v[j]]:
            continue
        repeat=int(v[j] in h)
        if len(h)-sum(x in h for x in blocked)<(9 if repeat else 5):
            continue
        if last!=t[j]:
            last=t[j]
            visible=np.count_nonzero(counts)
        if visible-len(h)-sum(x not in h and counts[x]>0 for x in blocked)>=(5 if repeat else 9):
            eligible[repeat].append(i)
    rng=np.random.default_rng(2026)
    selected=set()
    for group in eligible:
        selected.update(rng.choice(group,min(limit,len(group)),replace=False))
    rows=list(candidates(stream,n,selected))
    require(len(rows)==len(selected) and all(r[2] for r in rows),'Selection mismatch')
    print('Available',list(map(len,eligible)),'sampled',len(rows),flush=True)
    return rows


def main(name):
    torch.set_num_threads(2)
    model,paths,stream,n=setup(name)
    replay(name,model,paths,stream,n)
    controls={}
    for key,path in paths.items():
        seed=int(key[1])
        job=int(path.parent.name)+1
        folder=DATA/'runs'/('tgbl-'+name)/'tgat_no_enc'/f'seed{seed}'/str(job)
        m=json.loads((folder/'metrics.json').read_text())
        original=json.loads(path.with_name('metrics.json').read_text())
        ckpt=folder/'checkpoint.pkl'
        require(sha256_file(ckpt)==m['checkpoint_sha256'] and m['actual_seed']==seed and
                m['model']=='tgat_no_enc' and m['tgat_scoring']=='joint' and
                m['dataset_identity']['processed_fingerprint']==original['dataset_identity']['processed_fingerprint']
                and m['training_negative_policy']==original['training_negative_policy'] and
                m['training_mask_sha256']==original['training_mask_sha256'],str(job))
        controls[('B' if key[0]=='A' else 'D')+str(seed)]=ckpt
    hook=model.backbone.time_encoder.register_forward_hook(lambda m,a,out: torch.zeros_like(out))
    try:
        replay(name,model,controls,stream,n,output=ROOT/(name+'-controls.csv'))
    finally:
        hook.remove()
    paths.update(controls)
    val=len(model.val_data)
    history=tuple(x[:-n] for x in stream)
    score(model,paths,history,val,sample(history,val,128),OUT/name/'val','AB')
    limit=10000 if name=='uci' else 2048
    rows=sample(stream,n,limit)
    expected=(2033,5435) if name=='uci' else (2048,822)
    require(tuple(np.bincount([int(r[1]) for r in rows]))==expected,'Wrong test coverage')
    score(model,paths,stream,n,rows,OUT/name/'test','ABCD')
    from scripts.offset_report import report
    report(name)
    print('OFFSET PASS',name)


if __name__=='__main__':
    main(sys.argv[1])
