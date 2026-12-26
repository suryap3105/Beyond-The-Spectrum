"""Train-only estimators. One role for calibration, another for decision thresholds."""
from cohorts import roster,roles,OUT,P,S,K,R
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp

NAMES=['Ia','II','Ibc']


def centered(x):
    return x-x.mean(1,keepdims=True)


def ratio_forest(x,y,tr,seed,attempts=144):
    tree=ExtraTreesClassifier(n_estimators=attempts,min_samples_leaf=3,max_features=.6,
            class_weight='balanced',random_state=seed,n_jobs=1)
    tree.fit(x[tr],y[tr])
    # With balanced class weights, log contrasts estimate evidence under equal priors.
    return centered(np.log(tree.predict_proba(x).clip(.005)))


def matrix(tab,cols,tr):
    v=tab[cols].to_numpy(float)
    v[~np.isfinite(v)]=np.nan
    a=SimpleImputer(strategy='median',add_indicator=True).fit(v[tr]).transform(v)
    return StandardScaler().fit(a[tr]).transform(a).clip(-5,5)


def class_rank(x,Y,sub,tr,seed):
    # Matched discordant pairs. Equal contribution per Ibc subtype (capped).
    rng=np.random.default_rng(seed)
    m=np.c_[x,np.cos(x@rng.normal(size=(x.shape[1],192))/np.sqrt(x.shape[1])
                      +rng.uniform(0,2*np.pi,192))]
    pos=tr[Y[tr]==2]
    freq=pd.Series(sub[pos]).value_counts()
    w=np.array([1/np.sqrt(freq[s]) for s in sub[pos]])
    w=(w/w.mean()).clip(.5,2.)
    values=[];counts=[]
    for label in [0,1]:
        neg=tr[Y[tr]==label]
        close=neg[NearestNeighbors(n_neighbors=6,algorithm='brute').fit(x[neg]).kneighbors(x[pos],return_distance=False)]
        matches=np.c_[close,rng.choice(neg,(len(pos),4))]
        if label==1:
            iib=neg[sub[neg]=='SN IIb']
            if len(iib):
                matched=iib[NearestNeighbors(n_neighbors=1).fit(x[iib]).kneighbors(x[pos],return_distance=False)[:,0]]
                ib=np.isin(sub[pos],['SN Ib','SN Ib-pec'])
                matches[ib,-1]=matched[ib]
        delta=(m[pos,None,:]-m[matches]).reshape(-1,m.shape[1])
        yy=np.r_[np.ones(len(delta)),np.zeros(len(delta))]
        weights=np.tile(np.repeat(w,matches.shape[1]),2)
        reg=LogisticRegression(C=.012,fit_intercept=False,max_iter=400)
        reg.fit(np.r_[delta,-delta],yy,sample_weight=weights)
        z=reg.decision_function(m)
        values.append((z-z[neg].mean())/max(.05,z[neg].std()))
        counts.append(len(delta))
    # Relative ranking utility, not a calibrated likelihood ratio.
    return np.column_stack(values).clip(-5,5),counts


def calibrate(components,ca,Y,prior):
    # A nonnegative regularized log pool, trained exclusively on calibration events.
    z=np.stack(components,axis=2)
    theta0=np.r_[np.zeros(3),np.full(z.shape[2],1/z.shape[2])]
    def obj(t):
        a=z[ca]@t[3:]+np.log(prior)+t[:3]
        dp=softmax(a,1)
        val=(logsumexp(a,axis=1)-a[np.arange(len(ca)),Y[ca]]).sum()
        dp[np.arange(len(ca)),Y[ca]]-=1
        l2=np.r_[np.full(3,4.),np.full(z.shape[2],2.)]
        return val+.5*np.dot(t*l2,t),np.r_[dp.sum(0),np.einsum('ij,ijk->k',dp,z[ca])]+l2*t
    res=minimize(obj,theta0,jac=True,method='L-BFGS-B',bounds=[(-1,1)]*3+[(0,3)]*z.shape[2])
    assert res.success,res.message
    t=res.x
    return softmax(z@t[3:]+np.log(prior)+t[:3],axis=1),t


def cutoff(s,y,f):
    neg=np.sort(s[y!=2])[::-1]
    assert np.isfinite(neg).all()
    return np.nextafter(neg[int(f*len(neg))],np.inf)


def external(host,ys):
    # Only offset and host photometric redshift are present in both surveys.
    valid=ys.photoz.between(.001,.35)&ys.sep.between(0,30)&~ys.host.duplicated(False)
    return pd.DataFrame(dict(sep=np.log1p(ys.sep.clip(lower=0)),photoz=ys.photoz,
           portable=valid,active=False,confidence=valid.astype(float)),index=ys.index)


def estimate(out):
    h,Y,sp,_=roster()
    ys=pd.read_csv(out/'matched.csv',index_col='oid')
    g=pd.read_csv(out/'hosts.csv',index_col=0).loc[h.index]
    assert not g.received.fillna(False).any()
    F=pd.read_csv(out/'features.csv')
    L=pd.read_csv(out/'likelihoods.csv')
    views={a:v.set_index('oid') for a,v in F.groupby('arm')}
    ll={a:v.set_index('oid') for a,v in L.groupby('arm')}
    def data(arm,idx):return views[arm].loc[idx].reset_index(drop=True)
    # Only g/r enter the empirical features; extra bands change the generative component only.
    index=[('initial',h.index),('full',ll['full'].index),('masked',ll['masked'].index),
           *[(name,ys.index) for name in ['A','B','C','E']]]
    frames=[];physical=[];environments=[];addresses={};metadata=[];count=0
    for arm,idx in index:
        frames.append(data({'A':'B','E':'C'}.get(arm,arm),idx))
        physical.append(ll[arm].loc[idx])
        environments.append(g.loc[idx] if arm not in 'ABCE' else external(g,ys))
        addresses[arm]=np.arange(count,count+len(idx));count+=len(idx)
        if arm in ['A','B','C','E']:
            metadata.append(pd.DataFrame(dict(oid=idx,view=arm,domain='yse',fold=-1)))
        else:
            meta=h.loc[idx]
            metadata.append(pd.DataFrame(dict(oid=idx,view=arm,domain=np.where(meta.quality,'dense','sparse'),fold=meta.fold.to_numpy())))
    meta=pd.concat(metadata,ignore_index=True)
    aa=pd.concat(frames,ignore_index=True)
    env=pd.concat(environments,ignore_index=True)
    ell=pd.concat(physical,ignore_index=True)
    # Temper the per-event template evidence at high visit counts (correlated template errors).
    def phys(key):
        l=ell[[key+'_'+n for n in NAMES]].to_numpy()
        if key=='ell': return centered(l/np.sqrt(np.maximum(1,ell.n.to_numpy()[:,None]/4))).clip(-8,8)
        return centered(l/np.sqrt(np.maximum(1,ell.n.to_numpy()[:,None]/4))).clip(-8,8)
    ell0=phys('ell')
    raw=ell[['ell_'+n for n in NAMES]].values
    physrank=np.minimum(raw[:,2]-raw[:,0],raw[:,2]-raw[:,1])
    shape_cols=[c for c in aa if c!='arm' and not c.startswith(('student','ssl'))]
    student=[c for c in aa if c.startswith('student')]
    ssl=[c for c in aa if c.startswith('ssl')]
    calls={};logs=[];calpred=[];ranks=[]
    seen=np.zeros(len(meta),int)
    for k in range(5):
        tr,ca,th,te=roles(k,h)
        ca=ca[sp[ca]];th=th[sp[th]]
        assert np.array_equal(h.index,meta.oid.iloc[:len(h)])
        prior=(np.bincount(Y[tr[sp[tr]]],minlength=3)+1.)/(sp[tr].sum()+3)
        seed=P['seed']+k
        x=matrix(aa,shape_cols,tr)
        spec=matrix(aa,student,tr); time=matrix(aa,ssl,tr)
        tree=ratio_forest(x,Y,tr,seed)
        zs=ratio_forest(np.c_[x,spec],Y,tr,seed)
        soft=ratio_forest(np.c_[x,spec[:,:3]],Y,tr,seed)
        selfsup=ratio_forest(np.c_[x,time],Y,tr,seed)
        pair,counts=class_rank(np.c_[x,ell0],Y,h.subtype.values,tr,seed)
        rank=centered(np.c_[-pair[:,0],-pair[:,1],np.zeros(len(pair))])
        host=[]
        for use,cols in [('active',['gr','ri','rmag','radius','offset','sb','z']),
                         ('portable',['sep','photoz'])]:
            flag=env[use].eq(True).values
            eligible=tr[flag[tr]]
            assert np.bincount(Y[eligible],minlength=3).min()>2
            base=ratio_forest(matrix(env,cols,eligible),Y,eligible,seed)
            reliability=np.where(flag,env.confidence.fillna(0).values,0)
            host.append(base*reliability[:,None])
        # Cross-survey host uses a separate estimator trained on the shared fields only.
        mix=[tree,ell0,rank]
        groups={'shape':[tree],'evidence':[ell0],'omit_selection':[phys('raw')],
                'omit_limits_and_selection':[phys('nolimit')],'pairwise':[rank],
                'joint':mix,'host':[host[0]],'host_shared':[host[1]],'fusion':mix+[host[0]],
                'shared':mix+[host[1]],'student':[zs,ell0,rank],'soft_student':[soft,ell0,rank],
                'ssl':[selfsup,ell0,rank],'all':mix+[host[0],zs,selfsup],
                'equal_prior':[ell0],'similarity':[rank]}
        # Average posterior and thresholds over rotations on held-out external parents only.
        take=(meta.fold.values==k)|(meta.fold.values==-1)
        seen[take]+=1
        ranks.append(pd.DataFrame(dict(oid=meta.oid[take],view=meta.view[take],rotation=k,
              pair_vs_Ia=pair[take,0],pair_vs_II=pair[take,1],log_bf_min=physrank[take])))
        for name,parts in groups.items():
            post,coef=calibrate(parts,ca,Y,prior)
            score=post[:,2]
            if name=='equal_prior':score=physrank
            if name=='similarity':score=pair.min(1)
            cut56=cutoff(score[th],Y[th],56/1410)
            cut12=cutoff(score[th],Y[th],12/1410)
            # Normalize thresholds against the same model score. Exact ties stay below.
            pack=np.c_[post,score,np.full(len(post),cut56),np.full(len(post),cut12)]
            calls.setdefault(name,np.zeros_like(pack))[take]+=pack[take]
            logs.append(dict(model=name,rotation=k,n_train=len(tr),train_ibc=sum(Y[tr]==2),
                 n_cal=len(ca),cal_ibc=sum(Y[ca]==2),n_th=len(th),th_ibc=sum(Y[th]==2),
                 pairs_ia=counts[0],pairs_ii=counts[1],cut56=cut56,cut12=cut12,
                 **{'coef'+str(j):c for j,c in enumerate(coef)}))
        print('Rotation',k,flush=True)
    assert np.array_equal(seen,np.where(meta.fold==-1,5,1))
    for tag in calls:calls[tag]/=seen[:,None]
    # H predictions are carried through unchanged. H scoring uses the original support rule.
    base=np.load(K/'pred.npz')
    assert np.array_equal(base['ids'],h.index[sp])
    meta['host']=env.active.eq(True);meta['portable']=env.portable.eq(True)
    meta.to_csv(out/'order.csv',index=False)
    pd.concat(ranks).to_csv(out/'pair_scores.csv',index=False)
    pd.DataFrame(logs).to_csv(out/'fits.csv',index=False)
    np.savez_compressed(out/'estimates.npz',**calls)

if __name__=='__main__':estimate(OUT)
