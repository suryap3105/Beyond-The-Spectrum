"""Separate trained decisions, retrospective count targets and identity retention."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from precision_data import DEST,CACHE

def cohort():
    return pd.read_csv(DEST/'cohort.csv',index_col='parent',float_precision='round_trip')

def baseline():
    d=pd.read_csv(CACHE/'queue_ZTF.csv',index_col='parent',float_precision='round_trip')
    assert len(d)==2764 and d.index.is_unique and d.y.sum()==107
    p=cohort()
    tr=p[p.status.eq('train')]
    labels=['Ia','II','Ibc']
    prior=tr.family.value_counts().reindex(labels).values
    d['old_cost']=(d[['final_Ia','final_II','final']].values/np.sqrt(prior)).argmax(1)==2
    d['old_cut']=d.final>=d.loc[d.y==1,'final'].nlargest(65).min()
    d['preserve']=d.old_cut&d.y.eq(1)
    assert d.old_cut.sum()==128 and d.preserve.sum()==65 and d.old_cost.sum()==105 and d.y@d.old_cost==55
    return d

def decision(d,keep):
    k=np.asarray(keep,bool)
    tp=int(d.y@k)
    fp=int(k.sum()-tp)
    return dict(tp=tp,fp=fp,precision=tp/max(tp+fp,1),recall=tp/max(d.y.sum(),1),
        F1=2*tp/max(d.y.sum()+tp+fp,1),retained=int((k&d.preserve).sum()),
        new=int((k&~d.preserve)@d.y),lost=int((~k&d.preserve).sum()),
        Ia=int((k&d.family.eq('Ia')).sum()),IIb=int((k&d.label.eq('SN IIb')).sum()),
        II_other=int((k&d.family.eq('II')&d.label.ne('SN IIb')).sum()),
        sparse=int((k&d.n.lt(14))@d.y),target=bool(tp>=65 and fp<=20 and (k&d.preserve).sum()==65))

def metric(d,p,name):
    p=pd.Series(np.asarray(p),index=d.index)
    assert np.isfinite(p).all()
    y=d.y
    target=int(np.ceil(.6*y.sum()))
    s=p[y==1].nlargest(target).min()
    r=decision(d,p>=s)
    out=dict(arm=name,N=len(d),positive=int(y.sum()),AP=average_precision_score(y,p),
        Brier=np.mean((y-p)**2),AUC=roc_auc_score(y,p),threshold=s,**r)
    order=d.assign(score=p).groupby('score').y.agg(['size','sum']).sort_index(ascending=False).cumsum()
    neg=order['size']-order['sum']
    for limit in (20,27,40,49):
        out[f'tp{limit}']=int(order.loc[neg<=limit,'sum'].max()) if (neg<=limit).any() else 0
    low=p[d.preserve].min()
    kept=decision(d,p>=low)
    out.update(all_original_fp=kept['fp'],all_original_tp=kept['tp'])
    return out

def cost_ratio(p,prior):
    q=p/np.sqrt(np.asarray(prior))
    return q[:,2]/np.maximum(q[:,:2].max(1),1.e-12)
