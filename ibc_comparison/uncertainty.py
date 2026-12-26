"""Paired, tie-aware fixed-score inference. Every replicate reranks each queue."""
import numpy as np
import pandas as pd
from common import OUT,stats,OA
from threadpoolctl import threadpool_limits


def draw(y,p,blocks,w):
    order=np.argsort(-p,kind='stable')
    end=np.flatnonzero(np.r_[np.diff(p[order])!=0,True])
    n=w[:,order].cumsum(axis=1)[:,end]
    h=(w[:,order]*y[order]).cumsum(axis=1)[:,end]
    mass=h[:,-1].clip(1)
    ap=(np.diff(h,prepend=0,axis=1)*h/n.clip(1)).sum(1)/mass
    r02=np.where(50*(n-h)<=(n[:,-1]-h[:,-1])[:,None],h,0).max(1)/mass
    loss=w@((y-p)**2)/len(p)
    hits=np.zeros(len(w))
    for b in blocks:
        o=b[np.argsort(-p[b],kind='stable')]
        last=np.r_[np.diff(p[o])!=0,True]
        c=np.cumsum(w[:,o],axis=1)
        a=np.cumsum(w[:,o]*y[o],axis=1)
        hits+=np.where((c<=10)&last,a,0).max(1)
    return np.column_stack([ap,-loss,hits,r02])


def paired(frame,groups,tag,ref,arms,draws=4000):
    y=frame.y.to_numpy(int)
    qs=[ref]+arms
    rng=np.random.default_rng(901)
    blocks=[np.where(groups==k)[0] for k in np.unique(groups)]
    p={k:frame[k].values for k in qs}
    samples=[]
    for start in range(0,draws,100):
        w=np.ones((min(100,draws-start),len(y)),dtype=np.int16)
        for b in blocks:
            w[:,b]=rng.multinomial(len(b),np.full(len(b),1/len(b)),size=len(w))
        if start==0:
            w=np.vstack([np.ones_like(w[:1]),w])
        samples.append(np.stack([draw(y,p[k],blocks,w) for k in qs],axis=1))
    scores=np.concatenate(samples)
    for j,k in enumerate(qs):
        s=stats(y,groups,p[k])
        np.testing.assert_allclose(scores[0,j],[s['AP'],-s['Brier'],s['hits'],s['R02']])
    dif=scores[:,1:]-scores[:,:1]
    l,h=np.quantile(dif[1:],[.025,.975],axis=0)
    rows=[]
    for j,k in enumerate(arms):
        for i,name in enumerate(['AP','Brier_reduction','hits','R02']):
            rows.append(dict(panel=tag,ref=ref,arm=k,metric=name,change=dif[0,j,i],lo=l[j,i],hi=h[j,i]))
    print(tag,len(y),flush=True)
    return rows


def run():
    intervals=[]
    for name in ['folds_noz','folds_z','chronological']:
        d=pd.read_csv(OUT/(name+'.csv'),float_precision='round_trip')
        if name=='chronological':
            for c in ['F0','B0.50']:
                intervals+=paired(d,d.Fold.values,name,c,['pair','host'])
        else:
            intervals+=paired(d,d.Fold.values,name,'Superphot',['pair','GBM','balanced'])
    d=pd.read_csv(OUT/'binary_identified.csv',float_precision='round_trip')
    intervals+=paired(d,d.year.values,'archive','spec_OANet_binary',
                      ['spec_blend_cal','none_blend_cal','spec_dual','spec_GMM_prior_years'])
    intervals+=paired(d,d.year.values,'archive','spec_GMM_prior_years',['spec_blend_cal'])
    arms=['phys_pair','phys_blend','shape_GBM','z_GBM','fallback_blend']
    evidence=pd.read_csv(OA/'results/evidence.csv').set_index('parent')
    failures=pd.read_csv(OA/'results/predictions.csv').query('origin==survey').set_index('parent')
    results=[]
    for survey in ['ATLAS','ZTF']:
        allviews=pd.read_csv(OUT/(survey+'_scores.csv.gz'),float_precision='round_trip')
        d=allviews.query('survey==origin & view=="base"').set_index('parent')
        intervals+=paired(d,d.year.values,survey,'OANet',arms)
        tables=[]
        for arm in ['Villar','OANet']+arms:
            keep=d.groupby('year')[arm].rank(ascending=False,method='max')<=10
            ref=d.groupby('year').OANet.rank(ascending=False,method='max')<=10
            s=d[['survey','year','label','family','n','y']].copy()
            s['score']=d[arm]
            s['rank']=d.groupby('year')[arm].rank(ascending=False,method='max')
            s['selected']=keep
            s['OANet_selected']=ref
            s['arm']=arm
            for mode in ['thin','d14','d30','d60','half']:
                z=allviews[(allviews.survey==survey)&(allviews.view==mode)].set_index('parent')
                s[mode]=z[arm]
                s[mode+'_selected']=z.groupby('year')[arm].rank(ascending=False,method='max')<=10
            tables.append(s)
            masks={'all':d.y>=0,'sparse':d.n<14,'dense':d.n>=14,
                   'failed':failures.loc[d.index,'failed'],'no_conflict':~evidence.loc[d.index,'cross_boundary'],
                   'no_II':d.family!='II','no_Ia':d.family!='Ia',
                   'has_z':d.z.notna(),'missing_z':d.z.isna()}
            masks.update({str(k):d.year==k for k in d.year.unique()})
            for sub,mask in masks.items():
                g=d[mask]
                if g.y.nunique()!=2:
                    continue
                # Calibration summary, ten fixed-width bins
                err=(g[arm]-g.y).groupby(np.minimum(9,(g[arm]*10).astype(int))).sum().abs().sum()/len(g)
                results.append(dict(survey=survey,arm=arm,group=sub,ece10=err,
                                    actual_hits=d.loc[mask&keep,'y'].sum(),
                                    annual_ii=(mask&keep&d.family.eq('II')).sum(),
                                    annual_ia=(mask&keep&d.family.eq('Ia')).sum(),
                                    retained=d.loc[mask&ref&keep,'y'].sum(),
                                    new=d.loc[mask&~ref&keep,'y'].sum(),
                                    lost=d.loc[mask&ref&~keep,'y'].sum(),
                                    **stats(g.y,g.year,g[arm])))
        pd.concat(tables).to_csv(OUT/(survey+'_errors.csv'),index_label='parent')
    pd.DataFrame(results).to_csv(OUT/'strata.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'paired.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
