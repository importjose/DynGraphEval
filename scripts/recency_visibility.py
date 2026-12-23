"""Counterexample to interpreting a null recency edit as learned indifference."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import TemporalData
from scripts.swap_replay import TGATModel, sha256_file, require
from scripts.fetch_swap import selected


def history(swap, extra):
    # Zero-based IDs. Source 0 and partner 1 exchange targets 2 and 3.
    x,y = (3,2) if swap else (2,3)
    edges = [(0,x,10),(1,y,10),(0,y,20),(1,x,20)]
    if extra:
        edges.insert(0,(0,4,1))
    u,v,t = torch.tensor(edges).T
    return TemporalData(src=u,dst=v,t=t,msg=torch.zeros(len(t),1))


@torch.inference_mode()
def run():
    records=[]
    for extra in (False,True):
        for swap in (False,True):
            d=history(swap,extra)
            m=TGATModel(None,5,1,d,d[:0],d[:0],torch.device('cpu'))
            m.backbone.eval()
            m.link_predictor.eval()
            for folder,seed,h in selected():
                if not folder.startswith('tgbl-uci/'):
                    continue
                root=Path('reports/swap/weights')/folder
                ckpt=root/'checkpoint.pkl'
                require(sha256_file(ckpt)==json.loads((root/'metrics.json').read_text())['checkpoint_sha256'],folder)
                m.load_checkpoint(str(ckpt))
                # Internal IDs start at one. Score both destinations in the same batch.
                z=m.backbone.compute_node_temporal_embeddings(np.array([1,3,4]),
                    np.full(3,30.),current_layer_num=2,num_neighbors=20)
                scores=m.link_predictor(z[:1].expand(2,-1),z[1:]).flatten()
                records.append(dict(cell='AC'[h]+str(seed),extra_history=extra,swap=swap,
                    latest='X' if swap else 'Y',embedding_max_diff=(z[1]-z[2]).abs().max().item(),
                    x_minus_y=(scores[0]-scores[1]).item()))
    return pd.DataFrame(records)


if __name__=='__main__':
    torch.set_num_threads(1)
    result=run()
    print(result.groupby('extra_history').agg({'embedding_max_diff':['min','max'],'x_minus_y':['min','max']}))
    result.to_csv('docs/dissertation/recency-visibility.csv',index=False)
