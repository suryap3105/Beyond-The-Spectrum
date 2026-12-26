"""Raw and cached inference for supplementary day-90 checks."""
import pandas as pd
import numpy as np
from extend_features import one,validate,prepare,EMPTY,OUT
from extend_policy import model,score
from early_predict import EarlyCandidate
from threadpoolctl import threadpool_limits
from extend_model import config

def builder(x,tags):
    return {tag:score(model(tag)[0].predict(x[config(tag)]),model(tag)[2]) for tag in tags}

def cached(d,tags,panel='base',all_tables=False):
    tables={}
    for arm in set(map(config,tags)):
        view='thin' if panel=='thin' else 'base'
        a=pd.read_parquet(OUT/f'physical_{view}_{arm}.parquet').loc[d.index]
        if panel=='original_input' and arm=='fixed':
            ix=d.index[d.z.isna()]
            a.loc[ix]=pd.read_parquet(OUT/'physical_base_free.parquet').loc[ix]
        if panel=='original_input' and arm=='plain':
            ix=d.index[d.z.isna()]
            a.loc[ix]=pd.read_parquet(OUT/'physical_base_plain_free.parquet').loc[ix]
        tables[arm]=a
    return builder(tables,tags),tables if all_tables else tables['fixed']

def inference(visits,info,limits,previous_flux,host,extended_flux,tags,queue=None,all_tables=False):
    """Pass previous_flux in [-40,21], extended_flux in [-40,90] at zero point 27.5."""
    with threadpool_limits(limits=1):
        old=EarlyCandidate().predict(visits,info,limits,previous_flux,host,queue)
        tables={}
        for mode in set(map(config,tags)):
            rows=[]
            for k in old.index:
                r=info.loc[k]
                z=r.get('z',np.nan)
                if pd.isna(z):z=r.get('catalog',np.nan)
                if mode=='free' or pd.isna(z):z=np.nan
                v=validate(visits[k],90)
                f=prepare(v,np.asarray(extended_flux.get(k,[]),float)) if mode!='plain' else EMPTY
                rows.append(one(v,np.array([r.ext0,r.ext1]),z,f))
            tables[mode]=pd.DataFrame(rows,index=old.index)
        return old,builder(tables,tags),tables if all_tables else tables['fixed']

