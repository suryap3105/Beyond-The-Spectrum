"""Post-hoc checks for archive selection, component orientation and supervised calibration."""
import warnings
from public import read, OUT, stats, np, pd, mixture
from learn import trees, boost, calibrate, cutoff
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from phase import published


def opportunity(x):
    t,b,f,e=x.T
    return np.log([len(t),np.ptp(t),np.median(e/f),np.max(f/e)])


def fit(x,y,t):
    forest=trees(x,y,t,leaf=3,count=800)[:,1]
    gb=boost().fit(x,y).predict_proba(t)[:,1]
    return np.column_stack([forest,gb,(forest+gb)/2])


def run():
    a={k:read(k) for k in ('spec','phot','none')}
    matched=sorted(set.intersection(*(set(d.index[d.year.between(2018,2023)]) for d,_ in a.values())))
    d,c=a['spec']
    d=d.loc[matched]
    tr=d.index[d.year<=2020]
    te=d.index[d.year>=2021]
    y=d.loc[tr,'y'].values
    out=pd.read_csv(OUT/'binary_scores.csv',float_precision='round_trip')
    out.index=te
    assert d.loc[te,'y'].equals(out.y) and d.loc[te,'year'].equals(out.year)
    assert len(set(te)&set(tr))==0
    features=['v','ni','mass','c','stretch','ratio','salt','arnett']
    opp=pd.DataFrame([opportunity(c[k]) for k in matched],index=matched)
    # Test stress only. Match with labels to define the sample, never to change the scores.
    space=(opp.loc[te]-opp.loc[tr].mean())/opp.loc[tr].std()
    yes=space.loc[out.y==1]
    no=space.loc[out.y==0]
    costs=cdist(yes,no)
    idx,col=linear_sum_assignment(np.repeat(costs,3,axis=0))
    ids=yes.index.append(no.index[col])
    assert ids.is_unique and len(ids)==4*len(yes)
    out['matched']=out.index.isin(ids)
    out['opportunity']=trees(opp.loc[tr].values,y,opp.loc[te].values,count=500)[:,1]
    out['n_visits']=np.exp(opp.loc[te,0]).round().astype(int)
    out['span']=np.exp(opp.loc[te,1])
    rows=[]
    def record(panel,case,arm,s,p=None,cut=.5):
        if p is None:
            p=s[case+'_'+arm]
        r=stats(s.y,s.year,p)
        sel=p>=cut
        hit=int(s.y@sel)
        rows.append(dict(panel=panel,case=case,arm=arm,cut=cut,**r,policy_tp=hit,policy_fp=sel.sum()-hit,
                         policy_f1=2*hit/(s.y.sum()+sel.sum())))
    record('all','spec','timing_SNR',out,out.opportunity)
    for case,(full,_) in a.items():
        print('Processing',case,flush=True)
        f=full.loc[matched]
        x=f.loc[tr,features].values
        t=f.loc[te,features].values
        u=f.loc[tr,['v','ni']].values
        raw=mixture(u,u)
        # Anchor the unsupervised components with earlier labels only.
        flip=raw[y==1].mean()<raw[y==0].mean()
        g=out[case+'_GMM_prior_years']
        out[case+'_anchored']=1-g if flip else g
        out[case+'_success']=f.loc[te,'success']
        out[case+'_chi_only']=trees(x[:,5:],y,t[:,5:],count=800)[:,1]
        oof=np.zeros((len(x),3))
        for i,j in StratifiedKFold(5,shuffle=True,random_state=19).split(x,y):
            oof[j]=fit(x[i],y[i],x[j])
        future=fit(x,y,t)
        assert np.allclose(future[:,0],out[case+'_dual'],atol=1.e-12,rtol=0)
        for j,name in enumerate(['forest','gb','blend']):
            cal,p=calibrate(oof[:,j],y,future[:,j])
            cut=cutoff(y,cal)
            arm=name+'_cal'
            out[case+'_'+arm]=p
            record('all',case,arm,out,p,cut)
        for panel,s in [('all',out),('matched_1to3',out[out.matched]),
                        ('success',out[out[case+'_success']==1])]:
            for arm in ['OANet_binary','GMM_prior_years','GMM_batch','anchored','dual','dual_no_chi',
                        'chi_only','hybrid','forest_cal','blend_cal']:
                if panel=='all' and arm.endswith('_cal'):
                    continue
                record(panel,case,arm,s)
    for z in [False,True]:
        sp=published(z)
        # Ibc versus Ia only. Superphot+ remains a five-class prediction.
        s=out.join(sp,how='inner')
        print('Superphot+ overlap',z,pd.crosstab(s.Label,s.y),flush=True)
        s=s[s.Label.eq(4*s.y)].copy()
        case='spec' if z else 'none'
        record('overlap',case,'Superphot',s,s.pSNIbc)
        record('overlap',case,'Superphot_conditional',s,s.pSNIbc/(s.pSNIbc+s.pSNIa))
        for arm in ['OANet_binary','dual','blend_cal','anchored']:
            record('overlap',case,arm,s)
    out.to_csv(OUT/'binary_identified.csv',index_label='oid')
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'binary_checks.csv',index=False)
    print(df.query("panel=='all'")[['case','arm','AP','Brier','R02','hits','cut','policy_tp','policy_fp','policy_f1']].round(4).to_string(index=False))
    # Notebook scoring tries both label permutations. Report that explicitly only for the
    # original same-batch mixtures, separate from the early-year component orientation.
    mix=pd.read_csv(OUT/'mixtures.csv')
    mix['flip_for_accuracy']=mix.accuracy<.5
    mix['aligned_accuracy']=np.maximum(mix.accuracy,1-mix.accuracy)
    tp=np.where(mix.flip_for_accuracy,mix.positives-mix.TP,mix.TP)
    fp=np.where(mix.flip_for_accuracy,mix.N-mix.positives-mix.FP,mix.FP)
    mix['aligned_recall']=tp/mix.positives
    mix['aligned_precision']=tp/(tp+fp)
    mix.to_csv(OUT/'mixtures_aligned.csv',index=False)


if __name__=='__main__':
    warnings.filterwarnings('ignore',message='X does not have valid feature names')
    with threadpool_limits(limits=1):
        run()
