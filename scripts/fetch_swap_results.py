"""Verify the latest full batch on Athene. Transfer only paired per-user totals."""
import hashlib
import io
import sys
from pathlib import Path

import numpy as np

EXPECTED = {'uci': (8976, 1, 2182, 5435), 'review': (728919, 4, 574527, 822)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def reduce_chunk(z):
    cells = list(z['cells'])
    order = [cells.index(c+str(i)) for c in 'AC' for i in range(3)]
    n = len(z['events'])
    p = z['penalties'][order].reshape(2,3,n,20,14)
    pop = z['popularity']
    check(len(cells)==6 and p.max()<=2 and pop.max()<=2, 'Invalid penalties')
    # Reuse the Wikipedia contrasts, keeping the event axis before the draws.
    all_p = np.concatenate([p,np.broadcast_to(pop,(1,3,n,20,14))])
    values = metrics(all_p,z['repeat'][:,None])
    return list(values), np.stack(list(values.values())).transpose(2,0,1)


def collect(base,name,job,spec):
    import re
    total,parts,discoveries,returns = spec
    chunks = []
    for shard in range(parts):
        logs = sorted(base.glob(f'full-{name}-{job}-{shard}-*.log'),key=lambda x:x.stat().st_mtime)
        check(logs,f'Missing log {name} {job} task {shard}')
        log = logs[-1].read_text(errors='replace')
        match = re.search(fr'^FULL PASS {name} {shard} discoveries (\d+) returns (\d+) ([0-9a-f]{{64}})$',log,re.M)
        check(match and 'Pilot lists and ranks reproduced' in log and
              f'{name} 0 mismatches of 600' in log, f'{logs[-1]} failed checks\n{log[-1500:]}')
        folder = base/'reports/swap'/f'{name}-{shard}'
        digest = hashlib.sha256()
        last = total*shard//parts-1
        count = repeats = 0
        for path in sorted(folder.glob('[0-9]*.npz')):
            raw = path.read_bytes()
            digest.update(hashlib.sha256(raw).hexdigest().encode())
            with np.load(io.BytesIO(raw)) as z:
                event = z['events']
                check(last<event[0] and (np.diff(event)>0).all() and
                      event[-1]<total*(shard+1)//parts, f'Event overlap or range error {path}')
                last = event[-1]
                count += len(event)
                repeats += int(z['repeat'].sum())
                check(int(path.stem)==count, f'Chunk gap {path}')
                keys, values = reduce_chunk(z)
                chunks.append((np.column_stack([z['repeat'],z['known'],z['src']]),values))
        check((count-repeats,repeats,digest.hexdigest())==
              (int(match[1]),int(match[2]),match[3]), f'Counts or digest mismatch {folder}')
        print(name,job,shard,'PASS',count,'events',file=sys.stderr,flush=True)
    labels,values = [np.concatenate(x) for x in zip(*chunks)]
    check((len(labels),labels[:,0].sum())==(discoveries+returns,returns),f'{name} coverage')
    unique,index,sizes = np.unique(labels,axis=0,return_inverse=True,return_counts=True)
    sums = np.zeros((len(unique),*values.shape[1:]))
    np.add.at(sums,index.ravel(),values)
    return dict(labels=unique,sizes=sizes,sums=sums,keys=keys)


def remote():
    import subprocess
    root = Path.home()/'dyngrapheval-data'
    receipt = max(root.glob('swap-full-*/jobs.txt'),key=lambda p:p.parent.stat().st_mtime_ns)
    print(receipt,file=sys.stderr)
    jobs = {a:b.split(';')[0] for a,b,*_ in map(str.split,receipt.read_text().splitlines())}
    check(set(jobs)==set(EXPECTED) and all(j.isdigit() for j in jobs.values()),'Incomplete receipt')
    args = ['-X','-n','-P','-j',','.join(jobs.values()),'-o','JobID,State,ExitCode,Elapsed']
    try:
        status = subprocess.check_output(['sacct','--array',*args],text=True)
    except subprocess.CalledProcessError:
        status = subprocess.check_output(['sacct',*args],text=True)
    print(status,file=sys.stderr)
    out = dict(batch=receipt.parent.name,status=status)
    for name,spec in EXPECTED.items():
        result = collect(receipt.parent,name,jobs[name],spec)
        out.update({name+'_'+k:v for k,v in result.items()})
    for name,job in jobs.items():
        for i in range(EXPECTED[name][1]):
            ids = {f'{job}_{i}'}
            if EXPECTED[name][1]==1:
                ids.add(job)
            check(any(line.split('|')[0] in ids and line.split('|')[1:3]==['COMPLETED','0:0']
                      for line in status.splitlines()),
                  f'Check Slurm state for {job}_{i}')
    np.savez_compressed(sys.stdout.buffer,**out)


def report(path):
    import pandas as pd
    with np.load(path) as z:
        for name in EXPECTED:
            labels,sizes,sums,keys = [z[name+'_'+k] for k in ['labels','sizes','sums','keys']]
            rows = []
            for repeat in (0,1):
                for cohort in ('all','known'):
                    mask = (labels[:,0]==repeat) & ((labels[:,1]==1) | (cohort=='all'))
                    users,idx = np.unique(labels[mask,2],return_inverse=True)
                    counts = np.bincount(idx,weights=sizes[mask])
                    totals = np.zeros((len(users),len(keys),3))
                    np.add.at(totals,idx,sums[mask])
                    for weight,point in [('event',totals.sum(0)/counts.sum()),
                                         ('user',(totals/counts[:,None,None]).mean(0))]:
                        for k,metric in enumerate(keys):
                            rows.append(dict(outcome='return' if repeat else 'discovery',cohort=cohort,
                                             events=int(counts.sum()),users=len(users),weight=weight,
                                             metric=metric,mean=point[k].mean(),seed0=point[k,0],
                                             seed1=point[k,1],seed2=point[k,2]))
            df = pd.DataFrame(rows)
            df.to_csv(path.parent/(name+'-means.csv'),index=False)
            print(name,'preliminary MRR, paired events')
            print(df.query("weight=='event' and cohort=='all'").pivot(index='outcome',
                  columns='metric',values='mean')[['A_same','C_same','A_mixed','C_mixed','change']].round(5).to_string())


if __name__!='__main__':
    from scripts.wiki_swap import metrics

if __name__=='__main__':
    import inspect
    import subprocess
    from scripts.wiki_swap import metrics
    source = Path(__file__).read_text().split("if __name__!=")[0]+inspect.getsource(metrics)+"\nremote()\n"
    result = subprocess.check_output(['ssh','delgadoj2020@athene-login.hpc.fau.edu',
        'OPENBLAS_NUM_THREADS=1 ~/projects/DynGraphEval-uci/.venv/bin/python -B -'],input=source.encode())
    with np.load(io.BytesIO(result)) as z:
        folder = Path('reports/swap')/Path(str(z['batch'])).name
        folder.mkdir(exist_ok=True,parents=True)
    path = folder/'summary.npz'
    path.write_bytes(result)
    print('Saved',path,round(len(result)/2**20,1),'MiB')
    report(path)
