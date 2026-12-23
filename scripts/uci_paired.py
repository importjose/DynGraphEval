"""Pair UCI model gaps on the same messages across both evaluation rules."""
import numpy as np
import pandas as pd
from scripts.uci_analysis import DATA, DEST, require
from scripts.phase_three import events
from scripts.wiki_robustness import paired_intervals
from scripts.study_analysis import contrasts


def main():
    ranks = pd.read_csv("reports/uci/ranks.csv.gz")
    stream = pd.read_pickle(DATA/"datasets/tgbl_uci/ml_tgbl-uci.pkl")
    seq = pd.DataFrame(events(*(stream[k].to_numpy() for k in ("u","i","ts")),50859),
                       columns=["sender","repeat","old","n","recent","frequency","popular"])
    keep = seq.n.to_numpy()>0
    expected = stream.iloc[50859:][["u","i","ts"]].values
    for _,g in ranks.groupby("cell"):
        g = g.sort_values("event")
        require(np.array_equal(g.event,np.arange(len(seq))) and
                np.array_equal(g[["u","i","ts"]].values,expected) and
                np.array_equal(g.online.notna(),keep), "Unmatched rows")
    def matrix(name):
        x = ranks.pivot(index="cell",columns="event",values=name).sort_index()
        require(list(x.index)==[a+str(i) for a in "ABCD" for i in range(3)],"Missing cells")
        return x.to_numpy().reshape(4,3,-1)
    official, online = matrix("official"), matrix("online")
    rows=[]
    for repeat in (False,True):
        idx = keep & (seq.repeat.to_numpy()==repeat)
        users=seq.sender.to_numpy()[idx]
        effects={}
        for protocol, arr in [("official",official),("online",online),("change",online-official)]:
            scores=arr[:,:,idx]
            for key, val in {**dict(zip("ABCD",scores)),**contrasts(scores)}.items():
                effects[protocol,key]=val.T
        for j,c in enumerate("AC"):
            effects["online",c+"-recency"]=online[j*2][:,idx].T-seq.recent.to_numpy()[idx,None]
        values=np.stack(list(effects.values()),axis=-1)
        require(np.isfinite(values).all(),"Missing scores")
        unique, ids=np.unique(users,return_inverse=True)
        means=np.zeros((len(unique),3,len(effects)))
        np.add.at(means,ids,values)
        means/=np.bincount(ids)[:,None,None]
        for unit,src,x in [("event",users,values),("sender",unique,means)]:
            lo,hi=paired_intervals(src,x.mean(1),10000)
            for k,(protocol,key) in enumerate(effects):
                rows.append(dict(outcome="return" if repeat else "discovery",
                                 events=len(users),senders=len(unique),weight=unit,protocol=protocol,
                                 metric=key,mean=x[:,:,k].mean(),low=lo[k],high=hi[k],
                                 **{f"seed{i}":m for i,m in enumerate(x[:,:,k].mean(0))}))
    table=pd.DataFrame(rows)
    table.to_csv(DEST/"paired.csv",index=False,float_format="%.8f")
    print(table.query("metric=='C-A' or (weight=='event' and metric in ['A','C','interaction','C-recency'] and protocol!='change')").round(5).to_string(index=False))


if __name__=="__main__":
    main()
