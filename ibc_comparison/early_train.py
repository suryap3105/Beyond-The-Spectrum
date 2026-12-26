"""Paired expert models fitted only on the 1,054 historical training parents."""
from early_sources import *
from precision_pair import paired_input
from precision_data import bank
from precision_screen import Heads
from precision_model import vector
from precision_metrics import baseline,metric,cost_ratio,decision
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

def assemble(x,t,sed,aux,host,mode):
    base=vector(x,t,sed,pd.DataFrame(index=x.index),mode,'joint')
    # Fit timestamps and survey cuts are identical for the assisted and blind arms.
    u=paired_input(x,mode=='fixed')
    z=u.free_salt_z
    dm=25+5*np.log10(4282.75*z*(1+.775*z))
    h=host.copy()
    h['contrast']=h.r-x.peakmag
    h['host_absolute']=h.r-dm
    h['projected']=h.offset*(4282.75*z*(1+.775*z))*1e3/(206265*(1+z)**2)
    h['photocolor']=h.gr-(x.get('mag0',np.nan)-x.get('mag1',np.nan))
    h['radius_kpc']=h.radius*(4282.75*z*(1+.775*z))*1e3/(206265*(1+z)**2)
    h=h.add_prefix('host_')
    limit=aux.filter(regex='^(limit_gap|rise_max|bound_)').copy()
    for name in ['salt','arn','cool','plateau']:
        limit['constrained_'+name]=u['free_'+name+'_loss']+np.log1p(np.maximum(0,aux['bound_'+name]))*.2
    limit=limit.add_prefix('pre_')
    # Only comparable, continuously defined measurements. No source or missing-forced indicator.
    basic=aux.filter(regex='^(dip|rise[01]_|peak_day|first)').add_prefix('shape_')
    blocks={'shape':[base,basic],'limits':[base,basic,limit],'host':[base,basic,h],
            'both':[base,basic,limit,h]}
    return {name:pd.concat(v,axis=1) for name,v in blocks.items()}

def crossfit(x,tr):
    oof=pd.DataFrame(index=tr.index,columns=['Ia','II','Ibc'],dtype=float)
    for i,j in StratifiedKFold(5,shuffle=True,random_state=756).split(tr,tr.family):
        m=Heads().fit(x.loc[tr.index[i]],tr.iloc[i],np.ones(len(i)))
        oof.iloc[j]=m.predict(x.loc[tr.index[j]])
    assert np.allclose(oof.sum(axis=1),1.)
    return oof

def train(mode):
    p=cohort()
    x=bank(p.index)
    t=[bank(p.index,day) for day in [30,60]]
    sed=pd.read_parquet(DEST/'sed_base.parquet')
    aux=pd.read_parquet(ROOT/f'early_{mode}.parquet')
    host=pd.read_parquet(ROOT/'host.parquet')
    designs=assemble(x,t,sed,aux,host,mode)
    tr=p.query("status=='train'")
    te=p.query("status=='later'")
    assert tr.start.max()+90<te.start.min() and not set(tr.index)&set(te.index)
    d=baseline()
    output={}
    rows=[]
    for name,x in designs.items():
        assert x.index.equals(p.index) and x.columns.is_unique and not np.isinf(x.values).any()
        def fit(ids):
            return Heads().fit(x.loc[ids],tr.loc[ids],np.ones(len(ids)))
        model=fit(tr.index)
        a=model.predict(x.loc[d.index])
        assert np.allclose(a.sum(axis=1),1.)
        tag=mode+'_'+name
        if name=='both':
            oof=crossfit(x,tr)
            oof.to_csv(ROOT/(tag+'_oof.csv'))
        output[name]=pd.DataFrame(a,index=d.index,columns=['Ia','II','Ibc'])
        ratios=cost_ratio(a,model.prior)
        row=metric(d,a[:,2],tag)
        row.update({'cost_'+k:v for k,v in decision(d,ratios>1).items()})
        rows.append(row)
        joblib.dump(model,ROOT/(tag+'.joblib'),compress=1)
        print(tag,len(model.cols),round(row['AP'],4),row['cost_tp'],row['cost_fp'],flush=True)
    pd.concat(output,axis=1).to_parquet(ROOT/f'families_{mode}.parquet')
    return rows

if __name__=='__main__':
    with threadpool_limits(limits=1):
        m=pd.DataFrame(train('fixed')+train('free'))
        m.to_csv(ROOT/'families.csv',index=False)
        for arm in ['shape','limits','host','both']:
            a,b=[joblib.load(ROOT/f'{mode}_{arm}.joblib') for mode in ['fixed','free']]
            assert a.cols==b.cols and a.flat.get_params()==b.flat.get_params()

