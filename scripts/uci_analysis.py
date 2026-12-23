"""UCI history-only baselines and paired contrasts from the verified receipt."""
from itertools import groupby
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from scripts.phase_three import DATA, OUT, summarize, require
from scripts.phase_three_reviews import threshold, evaluate, uncertainty
from scripts.phase_two import histories
from scripts.study_analysis import contrasts

DEST = OUT / "uci"


def official(u, v, t, start, negatives):
    last = np.full(v.max()+1, -1, dtype=np.int64)
    pop = np.zeros_like(last)
    history = {}
    for now, group in groupby(range(len(u)), t.__getitem__):
        ids = list(group)
        for j in ids:
            if j < start:
                continue
            a, b = u[j], v[j]
            choices = np.r_[b, negatives[a,b,now]].astype(int)
            require(len(np.unique(choices)) == len(choices) == 1001, "Invalid official list")
            h = history.get(a, {})
            personal = np.array([h.get(k, -1) for k in choices])
            row = dict(sender=a, repeat=b in h)
            for name, values in [('personal_recent',personal), ('global_recent',last[choices]),
                                 ('popular',pop[choices]), ('familiar_first',personal>=0)]:
                rivals = values[1:]
                row[name] = 1/(1+(rivals>values[0]).sum()+.5*(rivals==values[0]).sum())
            yield row
        for j in ids:
            history.setdefault(u[j], {})[v[j]] = now
            pop[v[j]] += 1
            last[v[j]] = now


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    report = (DEST/"verified.txt").read_text()
    require("UCI GRID VERIFIED" in report, "Unverified run")
    scores = {line.split()[0]:float(line.split()[-1]) for line in report.splitlines() if "PASS MRR" in line}
    block = np.array([[scores[f"{cell}{i}"] for i in range(3)] for cell in "ABCD"])
    results = pd.DataFrame({**dict(zip("ABCD",block)), **contrasts(block)})
    results.loc["mean"] = results.mean()
    results.to_csv(DEST/"models.csv", float_format="%.7f")
    root = DATA/"datasets/tgbl_uci"
    d = pd.read_pickle(root/"ml_tgbl-uci.pkl")
    u,v,t = (d[k].to_numpy(dtype=np.int64) for k in ("u","i","ts"))
    train,test = np.searchsorted(t,np.quantile(t,[.7,.85]), side="right")
    require((train,test,len(d))==(41884,50859,59835),"Split changed")
    pd.DataFrame(summarize("uci",u,v,t,test)).to_csv(DEST/"familiar.csv",index=False)
    base = pd.DataFrame(official(u,v,t,test,pd.read_pickle(root/"tgbl-uci_test_ns.pkl")))
    rows = []
    for label, part in [('all',base), ('return',base[base.repeat]), ('discovery',base[~base.repeat])]:
        rows.append(dict(group=label,events=len(part),senders=part.sender.nunique(),
                         **part.drop(columns=["sender","repeat"]).mean()))
    pd.DataFrame(rows).to_csv(DEST/"official.csv",index=False)
    features = np.array(list(histories(u,v,t)))
    x,y = features[:,:-1],features[:,-1].astype(bool)
    first = d.groupby(["u","i"]).ts.transform("min").to_numpy()
    require(np.array_equal(first<t,y) and np.array_equal(y[test:],base.repeat),"Label mismatch")
    model = LogisticRegression(max_iter=1000).fit(x[:train],y[:train])
    require(model.n_iter_.max()<1000,"Fit failed")
    pred = dict(train=np.full(len(t)-train,y[:train].mean()),global_rate=x[train:,0],
                user_rate=x[train:,1],logistic=model.predict_proba(x[train:])[:,1])
    n = test-train
    cuts = {k:threshold(y[train:test],p[:n]) for k,p in pred.items()}
    scores = {k:p[n:] for k,p in pred.items()}
    evaluate(u[test:],x[test:,2]>0,y[test:],scores,cuts,DEST)
    uncertainty(u[test:],y[test:],scores).to_csv(DEST/"intervals.csv",index=False)


if __name__ == "__main__":
    main()
