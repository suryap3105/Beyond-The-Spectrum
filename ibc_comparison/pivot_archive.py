"""Independent fits on the common binary archive and held-year probability calibration."""
from pivot_model import *
from common import OUT,stats
from phase import published
from learn import calibrate,cutoff
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel,delayed


def binary(z):
    p=pd.read_csv(CACHE/'archive_meta.csv',index_col='oid')
    frame=pd.read_parquet(CACHE/'archive.parquet').loc[p.index]
    tr=p[p.year<2021]
    te=p[p.year>=2021]
    assert len(tr)==898 and len(te)==1016
    s=pd.read_csv(OUT/'binary_identified.csv',index_col='oid',float_precision='round_trip').loc[te.index]
    assert (s.y==te.y).all()
    with threadpool_limits(limits=1):
        for arm in ['dual','physics','empirical','all']:
            model=Branch(z,(19,41),arm).fit(frame.loc[tr.index],tr.y,np.zeros(len(tr)))
            pred=model.predict(frame.loc[te.index])
            s[arm]=pred['blend'][:,1]
            if arm=='all':
                for key in ['et','flat']:
                    s[key]=pred[key][:,1]
        oof=np.zeros(len(tr))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=19).split(tr,tr.y):
            model=Branch(z,(19,41)).fit(frame.loc[tr.index[a]],tr.y.iloc[a],np.zeros(len(a)))
            oof[b]=model.predict(frame.loc[tr.index[b]])['blend'][:,1]
        cal,s['cal']=calibrate(oof,tr.y.values,s['all'].values)
        cut=cutoff(tr.y.values,cal)
    ref='spec' if z else 'none'
    sp=published(z)
    match=s.join(sp,how='inner')
    match=match[match.Label.eq(match.y*4)].copy()
    match['conditional']=match.pSNIbc/(match.pSNIbc+match.pSNIa)
    rows=[]
    for group,g in [('all',s),('overlap',match),('matched_1to3',s[s.matched]),('sparse',s[s.n_visits<25])]:
        for name in ['pSNIbc','conditional','dual','physics','empirical','all','et','flat','cal']+[
            ref+'_'+a for a in ['OANet_binary','GMM_prior_years','GMM_batch','dual','blend_cal','hybrid']]:
            if name not in g:
                continue
            r=stats(g.y,g.year,g[name])
            dec=g[name]>=(cut if name=='cal' else .5)
            tp=int(dec@g.y)
            rows.append(dict(mode=ref,panel=group,arm=name,**r,cut=cut if name=='cal' else .5,
                    policy_tp=tp,policy_fp=dec.sum()-tp,policy_f1=2*tp/(dec.sum()+g.y.sum())))
    s['conditional']=match.conditional
    s['pSNIbc']=match.pSNIbc
    s.to_csv(CACHE/f'binary_{ref}.csv')
    return rows


if __name__=='__main__':
    r=Parallel(n_jobs=2)(delayed(binary)(z) for z in [False,True])
    d=pd.DataFrame(sum(r,[]))
    d.to_csv(CACHE/'binary_metrics.csv',index=False)
    print(d.query("panel in ['all','overlap']")[['panel','mode','arm','AP','Brier','hits','F1','policy_f1']].round(4).to_string(index=False))
