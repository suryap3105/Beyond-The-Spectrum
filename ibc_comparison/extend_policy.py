"""Exploratory comparisons with earlier-data thresholds. Queue flags never use the reference labels."""
import numpy as np
import pandas as pd
import joblib
from extend_model import objects,OUT,OLD,LABELS,ARMS,score
from precision_metrics import decision
from early_policy import interval
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score
from functools import lru_cache

@lru_cache(12)
def model(tag):
    return joblib.load(OUT/(tag+'.joblib'))

def read(panel='base'):
    _,tr,d=objects()
    d=d.copy()
    ref=pd.read_csv(OLD/'results.csv',index_col='parent',float_precision='round_trip').loc[d.index]
    assert (ref.label==d.label).all()
    d['preserve']=ref.preserve
    d['old_cut']=ref.old_cut
    d['at36']=ref.at36
    assert d.preserve.sum()==65 and d.at36[d.y.eq(0)].sum()==36
    return d,ref if panel=='base' else pd.read_csv(OLD/f'replay_{panel}.csv',index_col='parent',float_precision='round_trip').loc[d.index]

def load_test(tag,index):
    return pd.read_parquet(OUT/f'{tag}_test.parquet').loc[index]

def trials(a,cut):
    checks={}
    for level in ['all','core','loose','high','0.95','0.98']:
        for name in LABELS[:-1]:
            checks[name+'_'+level]=a[name]>cut.loc[name,level]
        checks['both_'+level]=checks['Ia_'+level]|checks['IIb_'+level]
        checks['all_'+level]=checks['both_'+level]|checks['II_'+level]
        for suffix in ['_linear','_trees']:
            checks['both'+suffix+'_'+level]=((a['Ia'+suffix]>cut.loc['Ia'+suffix,level])|
                                             (a['IIb'+suffix]>cut.loc['IIb'+suffix,level]))
    return pd.DataFrame(checks,index=a.index)

def study(tags=ARMS):
    d,ref=read()
    targets=['panel_queue','panel_recovery','panel_union','automatic_panel','automatic_panel_recovery']
    rows=[]
    for name in targets:
        rows.append(dict(arm='previous',rule='base',source=name,**decision(d,ref[name])))
    for tag in tags:
        a=load_test(tag,d.index)
        t=trials(a,model(tag)[1])
        for name in targets:
            for k,flag in t.items():
                b=ref[name]&~flag
                rows.append(dict(arm=tag,rule=k,source=name,**decision(d,b)))
        rows.append(dict(arm=tag,rule='standalone',source='cost',**decision(d,a.cost>1)))
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'trials.csv',index=False)
    show=z[z.source.eq('panel_queue')&z.retained.eq(65)]
    print('All originals retained by single-model checks')
    print(show.sort_values(['fp','IIb']).groupby('arm',sort=False).head(3)[
        ['arm','rule','tp','fp','retained','Ia','IIb','II_other']].to_string(index=False))
    return z

if __name__=='__main__':
    with threadpool_limits(limits=1):
        import sys
        study(sys.argv[1:] or ARMS)

