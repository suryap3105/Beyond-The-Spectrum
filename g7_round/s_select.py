"""Freeze primary choice from the paired out-of-season margins. No G7 path."""
from s_fit import *
def read_arm(arm,seed):
    folder=Path('rolling')/f'{arm}_{seed}'
    d.committed(folder/'receipt.json')
    r=d.read(folder/'receipt.json')
    assert r['reg']==REG and r['config']==d.sha(Path('S_CONFIG.json')) and r['arm']==arm and r['seed']==seed
    assert r['input_receipt']==d.sha(Path('inputs/receipt.json'))
    if arm=='C2':assert r['host_receipt']==d.sha(Path('host2020/receipt.json'))
    for name,sig in r['files'].items():d.pinned(folder/name,sig)
    return pd.read_parquet(folder/'margins.parquet'),pd.read_csv(folder/'folds.csv')
def paired(p):
    q=p[p.year.isin(cfg['years'])].copy()
    folds=None
    for arm in cfg['arm_order']:
        z,a=read_arm(arm,cfg['trial_seed'])
        assert q.index.equals(z.index) and q[z.columns[:-1]].equals(z.iloc[:,:-1])
        assert z.score.notna().eq(z.admit&z.supported).all()
        if folds is None:folds=a
        else:assert folds.equals(a[folds.columns])
        q[arm]=z.score
    assert q.C1.isna().equals(q.C2.isna())
    return q
def pick(s,k):
    assert k>0 and len(s)>=k
    rank=s.rank(method='max',ascending=False)
    return rank.le(k)
def members(q,c,scores):
    m=pd.Series(False,index=q.index)
    for y,k in c.items():
        ix=q.index[q.year.eq(y)]
        m.loc[ix]=pick(scores.loc[ix],k)
    return m
def choose():
    setup()
    d.committed(Path('s_select.py'))
    assert not Path('choice.json').exists()
    p,_=frame()
    c=capacities(p)
    q=paired(p)
    counts={}
    for arm in cfg['arm_order']:
        m=members(q,c,q[arm])
        counts[arm]=dict(found=int(q.kind[m].eq(1).sum()),reviews=int(m.sum()),
          queue_digest=d.hashlib.sha256('\n'.join(q.index[m]).encode()).hexdigest())
    diff=counts['C2']['found']-counts['C1']['found']
    selected='C2' if diff>=cfg['margin'] else 'C1'
    record=dict(selected=selected,delta=diff,minimum=3,totals=counts,capacities=c,registration=REG,
        seed=cfg['trial_seed'],n=len(q),ibc=int(q.kind.eq(1).sum()),implementation=d.audit['implementation'])
    save(Path('choice.json'),record)
    print(record)
if __name__=='__main__':choose()
