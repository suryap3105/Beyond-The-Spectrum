"""Acquire disjoint historical BTS SN IIb and SN Ib/c control examples."""
from extend_fetch import OUT,HERE
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
import joblib
from scipy.spatial.distance import cdist
BASE=HERE.parent
def sky(a):
    x,y=np.radians(a.ra),np.radians(a.dec)
    return np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]
def angle(a):
    d,m,s=map(float,a.split(':'))
    return (-1 if a.startswith('-') else 1)*(abs(d)+m/60+s/3600)
def candidates():
    old=pd.read_csv(HERE/'early/objects.csv')
    b=pd.read_csv(BASE/'oanet_0.8/data/raw/BTS.csv')
    b=b[b.type.isin(['SN IIb','SN Ib','SN Ic','SN Ic-BL','SN Ib/c'])&b.peakt.between(100,1170)].copy()
    b['parent']=b.IAUID.str.replace('^SN','',regex=True)
    b['oid']=b.ZTFID
    b['ra']=b.RA.map(angle)*15
    b['dec']=b.Dec.map(angle)
    b['z']=pd.to_numeric(b.redshift,errors='coerce')
    b['ext0']=b.A_V*3.3/3.1
    b['ext1']=b.A_V*2.29/3.1
    b['label']=b.type
    b['family']=np.where(b.type.eq('SN IIb'),'II','Ibc')
    b['peak_mjd']=b.peakt+57999.5
    reg=pd.read_csv(BASE/'v10/features/cohort.csv')
    prohibited=reg[reg.protected|reg.overlaps_later|reg.ambiguous]
    flow=pd.read_csv(BASE/'oanet_0.9/results/flow.csv')
    reserved=flow[flow.status.isin(['case_study','close','later','gap'])]
    exclude=pd.concat([old,prohibited,reserved],ignore_index=True).dropna(subset=['ra','dec'])
    near=cKDTree(sky(exclude)).query(sky(b))[0]*206264.8
    b=b[~b.oid.isin(exclude.oid)&~b.parent.isin(exclude.parent)&(near>10)&
        b.parent.str.match(r'^20(18|19|20)[a-zA-Z]+$')&b.z.between(.0001,.35)].copy()
    b=b[cKDTree(sky(b)).query(sky(b),k=2)[0][:,1]*206264.8>10]
    w=pd.read_csv(BASE/'v101_102r/sources/wise.csv',skipinitialspace=True)
    w['parent']=w['IAU name'].str.replace(r'^SN\s*','',regex=True)
    w=w[pd.to_numeric(w.JD,errors='coerce')<2459215.5]
    bad=set(w.loc[w.parent.isin(b.parent)&(w['Obj. Type']!=w.parent.map(b.set_index('parent').label)),'parent'])
    b=b[~b.parent.isin(bad)].copy()
    b['archive_match']=b.parent.isin(w.parent)
    assert b.parent.is_unique and b.oid.is_unique
    b[['parent','oid','ra','dec','label','family','z','ext0','ext1','peak_mjd','archive_match']].to_csv(OUT/'candidates.csv',index=False)
    print(pd.crosstab(b.label,b.archive_match))
if __name__=='__main__':candidates()

