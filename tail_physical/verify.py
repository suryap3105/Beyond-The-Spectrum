"""Verify preregistered feature-window mechanism and the committed outputs, without any refit."""
from identity import HERE,ROOT,OLD,R,OUT,CFG,frame,git,digest,write
import json, numpy as np, pandas as pd
from pathlib import Path

def verify():
    cfg,spec,seal,keys,table,safe=frame()
    data=json.loads((OUT/'run.json').read_text())
    assert data['config']==CFG
    for name,h in data['inputs'].items():assert digest(ROOT/name)==h,name
    for name,h in data['outputs'].items():assert digest(OUT/name)==h,name
    verified=safe[(safe.survey=='ZTF')&safe.block.isin(['2021-23','calibration'])]
    move=pd.read_csv(OUT/'paired_horizons.csv',index_col='parent',float_precision='round_trip')
    assert move.index.is_unique and set(move.index)==set(verified.index[verified.block=='2021-23'])
    extremes=pd.read_csv(OUT/'control_extremes.csv')
    lost=move[move.change=='lost']
    ids=sorted(set(extremes.parent)|set(lost.index))
    assert set(ids)<=set(verified.index)
    # Archived features are the actual columns selected in risk_control/physical.py.
    matrices={}
    for day in cfg['windows']:
        path=R/('physical_%d.parquet'%day)
        assert digest(path)==spec['files'][path.name]
        t=pd.read_parquet(path,filters=[('parent','in',ids)]).loc[ids]
        assert t.known_status.eq('fit').all()
        matrices[day]=t.filter(regex='^known_').drop(columns='known_status')
    a,b=matrices[60],matrices[90]
    assert a.columns.equals(b.columns)
    equal=a.eq(b)|(a.isna()&b.isna())
    rows=[]
    for k in ids:
        role='calibration control' if k in set(extremes.parent) else 'lost '+lost.at[k,'class']
        rows.append(dict(parent=k,role=role,features=len(a.columns),equal=int(equal.loc[k].sum()),
                         different=int((~equal.loc[k]).sum()),same_features=equal.loc[k].all()))
    write('feature_check.csv',rows)
    print(pd.DataFrame(rows).groupby(['role','features','same_features']).size().to_string())
    for day in cfg['windows']:
        assert digest(R/f'final_{day}_known.joblib')==spec['files'][f'final_{day}_known.joblib']
    assert spec['files']['final_60_known.joblib']!=spec['files']['final_90_known.joblib']
    ci=pd.read_csv(OUT/'per_positive.csv')
    assert len(ci)==428 and ci.parent.nunique()==107
    assert not ci.duplicated(['arm','view','parent']).any()
    for r in pd.read_csv(OUT/'tail_counts.csv').itertuples():
        z=ci[(ci.arm==r.arm)&(ci['view']==r.view)&(ci.C_i<=r.budget)]
        assert len(z)==r.tp and z.protected.sum()==r.protected_in_budget
    audit=pd.read_csv(ROOT/'audit/ranking.csv')
    for r in pd.read_csv(OUT/'partial_auc.csv').query("view=='archived_gated' and limit==0.0075").itertuples():
        row=audit[(audit.period=='2021-23')&(audit.arm==r.arm)].iloc[0]
        assert abs(row.pauc-r.standardized)<1e-12
    print('Verified input and output hashes, physical feature alignment, 428 rank entries, archived pAUC, frozen head hashes.')
if __name__=='__main__': verify()
