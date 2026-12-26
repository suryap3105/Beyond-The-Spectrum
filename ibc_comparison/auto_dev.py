"""Evaluation on 2021-23 only. No retrospective admission mask is passed to the classifier."""
from auto_policy import *
from auto_data import OUT
from extend_replay import cached
from extend_features import data,thin
from precision_metrics import DEST,decision,baseline
from precision_data import bank
from threadpoolctl import threadpool_limits

def inputs(d,panel='base'):
    fields=['parent',*FIELDS]
    e=pd.read_csv(OUT.parent/'early'/f'replay_{panel}.csv',usecols=fields,index_col='parent',float_precision='round_trip').loc[d.index]
    t=pd.read_parquet(DEST/f'calls_{panel}.parquet').loc[d.index]
    return stages(e,t)
def investigate():
    d=baseline()
    r=inputs(d)
    s,x=cached(d,TAGS,all_tables=True)
    p,c,f=data()
    a,q=screen(r,s,x,.08)
    m=(q.queue_wide|q.automatic|q.automatic_more)&(a.panel_queue|a.automatic_panel)
    v=pd.read_parquet(OUT.parent/'extended'/'stability.parquet').reindex(d.index)
    missing=m&v.fixed_II.isna()
    print('Additional visit tests',missing.sum(),flush=True)
    if missing.any():
        v.update(robust(c,p.loc[r.index],f,list(r.index[missing])))
    assert v.loc[m].notna().all().all()
    v.to_parquet(OUT/'stability_dev.parquet')
    free=bank(d.index)
    rows=[]
    for threshold in [.08,.10,.12,.14,.15,.16,.18,.2,.25,1.]:
        a,q=screen(r,s,x,threshold)
        h=complete(a,q,x,v,free,p.loc[d.index].catalog)
        for arm in ['queue_add','queue_add_multi','queue_primary','queue_stable','queue_final','queue_more','queue_max']:
            rows.append(dict(minimum=threshold,arm=arm,**decision(d,h[arm])))
        if threshold in [.14,.15,.12]:
            print(threshold,'admitted',decision(d,a.panel_queue),flush=True)
            h.to_csv(OUT/f'auto_{threshold}.csv')
            print('added vs assisted queue',d.loc[h.queue_final&~pd.read_csv(OUT.parent/'extended/final.csv',index_col='parent').queue_final,'label'].value_counts().to_dict())
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'admission.csv',index=False)
    print(t[t.arm.isin(['queue_final','queue_more'])][['minimum','arm','tp','fp','retained','Ia','IIb','II_other']].to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):investigate()

