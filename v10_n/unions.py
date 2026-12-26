"""Post-hoc alert unions. These are budget diagnostics, not fitted or promoted policies."""
from cohorts import OUT,R,K,roster,joblib
import numpy as np
import pandas as pd


def unions(out):
    h,Y,sp,_=roster()
    s=h[sp]; ids=s.index;y=Y[sp]
    visits=pd.read_csv(K/'visits.csv')
    v={k:sub.set_index('oid').loc[ids] for k,sub in visits.groupby('arm') if k in ('H','all90')}
    _,full,_,_,_,_=joblib.load(out/'observed.joblib')
    scores=pd.read_csv(out/'sparse_scores.csv')
    cases=pd.read_csv(R/'v10_m/results/remaining52.csv',index_col='oid')
    target=ids.isin(cases.index)
    stable=ids.isin(cases.index[cases.group=='always_Ia'])
    ref=np.load(K/'pred.npz')['H'][:,3]==2
    rows=[];details=[];pos=y==2
    for name,d in scores.groupby('model'):
        d=d.set_index('oid').loc[ids]
        add=(d.decision.values==2)&~ref
        sel=add|ref
        arm='all90' if name.startswith('full_') else 'H'
        cost=v[arm].attempts
        tp=sum(pos&sel);fp=sum(~pos&sel)
        pp=.083*tp/sum(pos);nn=.917*fp/sum(~pos)
        rows.append(dict(model=name,arm=arm,tp=tp,fp=fp,new_tp=tp-9,new_fp=fp-12,
              from52=sum(add&target),from38=sum(add&stable),recall=tp/sum(pos),precision=tp/(tp+fp),
              precision083=pp/(pp+nn),fpr=fp/sum(~pos),attempts=sum(cost),within56=fp<=56,
              strict=fp==12,targets=' '.join(s.parent[add&target])))
        for o in ids[add]:
            duration=full[o][-1,0]-s.at[o,'trigger'] if arm=='all90' else v[arm].at[o,'elapsed']
            obs=s.at[o,'spec_obs']-s.at[o,'trigger']
            end=90 if arm=='all90' else duration
            details.append(dict(model=name,oid=o,parent=s.at[o,'parent'],subtype=s.at[o,'subtype'],
              target=o in cases.index,always_Ia=o in cases.index and cases.at[o,'group']=='always_Ia',
              attempts=cost[o],
              last_data_day=duration,decision_day=end,spectrum_day=obs,
              before_spectrum=end<obs if np.isfinite(obs) else None))
    t=pd.DataFrame(rows)
    refdata=pd.read_csv(out/'changes.csv').query("rule in ['transfer56','frozen']").set_index('model').loc[t.model]
    assert np.array_equal(t.new_fp,refdata.new_fp) and np.array_equal(t.new_tp,refdata.new_tp)
    t.to_csv(out/'unions.csv',index=False)
    r=pd.DataFrame(details)
    r['host']=pd.read_csv(out/'hosts.csv',index_col=0).loc[r.oid].active.values
    r.to_csv(out/'union_additions.csv',index=False)

if __name__=='__main__':unions(OUT)
