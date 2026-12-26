"""Only blinded scores. Keep a permanent primary projection before making memberships."""
from go_common import *
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
import blind_adapter as ba
D=Q/'extraction'
J=Q/'hosts'
L=Q/'published'
K=Q/'compatibility'
T=Q/'physical_scores'
arms=('C2','P0prime','published')
def guard():
    card=frozen()
    commit_file('go_lock.py')
    commit_file('STAGE1_QUALITY.md')
    commit_file(K/'receipt.json','b6aa006')
    verify(D)
    assert verify(A)['rates_pass'] and verify(K)['compatible']
    assert verify(J)['labels'] is False
    assert not B.exists()
    p=pd.read_parquet(A/'support.parquet')
    a=pd.read_parquet(A/'admission.parquet')
    assert p.index.equals(a.index) and p.index.tolist()==manifest()[0]
    assert ba.stage1_check(len(p),int(p.status.eq('fit').sum()),int(a.admit.sum()))['rates_pass']
    return p,a,card
def physical():
    p,a,card=guard()
    assert not T.exists() and not W.exists()
    x=pd.read_parquet(A/'physical.parquet')
    h=pd.read_parquet(J/'features.parquet')
    c2=joblib.load('freeze/candidate.joblib')
    p0=joblib.load(P/'E/fit/P0prime.joblib')
    assert c2['recipe']=='C2' and p0['recipe']=='P0prime'
    assert list(x)==p0['cols']==card['features']==c2['cols']
    assert list(c2['host_cols'])==card['hosts']
    assert p.index.equals(x.index) and h.index.equals(p.index)
    ba.host_inputs(h,card['hosts'])
    pin(P/'E/fit.py','9313f4ba3cdca7ba32a96a64590fcb5a023b98e91c9999c883c2b80c514ea3f3')
    env=functions(P/'E/fit.py',['margin'],{'np':np,'pd':pd})
    predict=functions(Path('s_fit.py'),['apply_opened'],env)['apply_opened']
    T.mkdir()
    save(T/'start.json',dict(**stamp(),frozen=sha('freeze/receipt.json'),admission=sha(A/'receipt.json'),hosts=sha(J/'receipt.json')))
    with threadpool_limits(limits=1):
        s=ba.ranked_scores(x,h,a.admit,p.status.eq('fit'),c2,p0,predict)
    s.to_parquet(T/'scores.parquet')
    for k in arms[:2]:assert np.isfinite(s[k]).equals(a.admit & p.status.eq('fit'))
    seal(T,labels=False,scores=s.count().to_dict())
    print('Blind physical scores',s.count().to_dict(),flush=True)
def inputs():
    p,a,card=guard()
    assert verify(L)['decision']==sha(K/'receipt.json') and not verify(T)['labels']
    z=pd.read_parquet(L/'scores.parquet')
    y=pd.read_parquet(T/'scores.parquet')
    h=pd.read_parquet(J/'features.parquet')
    assert all(t.index.equals(p.index) for t in [z,y,h])
    assert z.idx.equals(p.idx) and z.admit.equals(a.admit) and z.bands.equals(p.bands)
    assert np.isfinite(z.published).equals(z.reason.eq('ok'))
    assert (z.published.isna() | (p.bands.eq(2)&a.admit)).all()
    f=p[['idx','peak_year','source','n','bands','status']].copy()
    f['admit']=a.admit
    f['host_status']=h.status
    f['distance_source']=h.method
    f['physical_reason']=np.select([~a.admit,~p.status.eq('fit')],['gate','fit'],default='ok')
    f['published_reason']=z.reason
    for k in arms:
        f[k]=z.published if k=='published' else y[k]
        assert np.isfinite(f[k]).equals(f['published_reason' if k=='published' else 'physical_reason'].eq('ok'))
    return f
def dependencies():
    return {str(d):sha(d/'receipt.json') for d in [D,A,K,J,T,L]}
def lock():
    f=inputs()
    assert not W.exists()
    W.mkdir()
    counts={}
    for k in arms:
        s=f[k]
        f[k+'_rank_end']=s.rank(ascending=False,method='max')
        take=ba.budget(s,f.admit)
        f[k+'_selected']=take
        high=f.loc[take].sort_values([k,'idx'],ascending=[False,True])
        high[['idx',k,k+'_rank_end']].to_csv(W/(k+'.csv'),lineterminator='\n')
        values=s.dropna().sort_values(ascending=False)
        border=None if len(values)<29 else float(values.iloc[28])
        cross=0 if border is None or len(high)==29 else int(values.eq(border).sum())
        counts[k]=dict(eligible=int(len(values)),missing=int(s.isna().sum()),reviews=len(high),
            boundary=border,crossing_tie_size=cross,unfilled=29-len(high),lowest_included=float(high[k].min()) if len(high) else None)
    f.to_parquet(W/'all.parquet')
    f.to_csv(W/'all.csv',lineterminator='\n')
    seal(W,labels=False,arms=counts,dependencies=dependencies(),compatibility=sha(K/'receipt.json'),protocol=sha('G7_GO.md'))
    print(json.dumps(counts,indent=2))
def verify_lock():
    q=verify(W)
    assert not q['labels'] and q['dependencies']==dependencies() and q['protocol']==sha('G7_GO.md')
    assert q['compatibility']==sha(K/'receipt.json')
    f=inputs()
    locked=pd.read_parquet(W/'all.parquet')
    pd.testing.assert_frame_equal(locked[f.columns],f)
    for k in arms:
        s=f[k].dropna().sort_values(ascending=False)
        keep=[]
        for value,g in s.groupby(s,sort=False):
            if len(keep)+len(g)>29:break
            keep.extend(g.index)
        actual=locked.index[locked[k+'_selected']].tolist()
        tab=pd.read_csv(W/(k+'.csv'),float_precision='round_trip').set_index('oid',verify_integrity=True)
        assert len(keep)==len(actual)==len(tab)==q['arms'][k]['reviews']<=29
        assert set(keep)==set(actual)==set(tab.index)
        assert tab[k].is_monotonic_decreasing and locked.loc[tab.index,k].equals(tab[k])
        assert len(s)==q['arms'][k]['eligible'] and f.loc[actual,'admit'].all()
        assert all(int((s>=v).sum())==r for v,r in zip(tab[k],tab[k+'_rank_end']))
    return locked
def check():
    f=verify_lock()
    assert not (Q/'queue_verification.json').exists()
    receipt=dict(**stamp(),queue_commit=git('log','-1','--format=%H','--',str(W)),n=len(f),
                receipt=sha(W/'receipt.json'),ledger=sha(W/'all.parquet'),labels_joined=False,
                counts={k:int(f[k+'_selected'].sum()) for k in arms},independent_sort=True)
    save(Q/'queue_verification.json',receipt)
    print(receipt)
if __name__=='__main__':
    {'physical':physical,'lock':lock,'check':check}[sys.argv[1]]()
