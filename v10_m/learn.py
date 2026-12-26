"""Fit per original rotation. Does not access missed-event tags, legacy arm outcomes or review."""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier
from lightgbm import LGBMClassifier
from sample import PLAN, K, J, roles, roster, thresholds
from models import calibrate


def targets(y):
    return [(np.ones(len(y),bool), y!=0),(y!=0,y==2),(np.ones(len(y),bool),y==2)]


def classifier(train,y,test,seed):
    ans = []
    for j,(use,target) in enumerate(targets(y)):
        et = ExtraTreesClassifier(n_estimators=160,min_samples_leaf=3,class_weight='balanced',
                                  max_features=.5,n_jobs=2,random_state=seed+j)
        gb = LGBMClassifier(n_estimators=90,num_leaves=9,learning_rate=.045,min_child_samples=16,
                reg_lambda=2.,colsample_bytree=.75,class_weight='balanced',verbosity=-1,
                random_state=seed+j,n_jobs=1,force_col_wise=True,deterministic=True)
        values = []
        for model in (et,gb):
            model.fit(train[use],target[use])
            # Accumulate tree votes in the same order on every run.
            if model is et:
                model.n_jobs = 1
            p = model.predict_proba(test)[:,1]
            values.append(logit(p.clip(.002,.998)))
        ans.append(np.mean(values,0))
    return np.array(ans).T


def fit(out,quantum=False):
    h,Y,sp,_ = roster()
    p = h[sp]
    y = Y[sp]
    ids = p.index.to_numpy(str)
    f = pd.read_csv(out/'features.csv')
    views = {a:g.set_index('oid') for a,g in f.groupby('arm')}
    u = pd.read_csv(out/'training.csv',index_col='oid')
    sy = u.reference_class.map({'Ia':0,'II':1,'Ibc':2}).to_numpy()
    cols = [c for c in f if c not in ('arm','oid','usable') and not c.startswith('sed_')]
    # Fixed sentinel preserves missingness. No statistics estimated from other folds.
    def xdata(name,idx):
        return views[name].loc[idx,cols].fillna(-999).to_numpy(float)
    visits = pd.read_csv(K/'visits.csv')
    vi = {a:g.set_index('oid').loc[ids].idx.to_numpy(int) for a,g in visits.groupby('arm')}
    z = np.load(K/'scores.npz')
    ref = np.load(J/'frozen.npz')
    for arm in ('H','direct','all30','all90'):
        assert np.array_equal(z['owners'][vi[arm]],ids)
    n = len(ids)
    results, fit_rows, shot_rows = {}, [], []
    seen = np.zeros(n,int)
    seed = PLAN['seed']
    for k in range(5):
        tr,cal,th,test = roles(k,h)
        ca0,th0,te = (np.flatnonzero(p.index.isin(h.index[a])) for a in (cal,th,test))
        seen[te] += 1
        cut = ref['cut'+str(k)].item()
        prob = z['p'+str(k)]
        hb = prob[vi['H']]
        ha = hb[:,2]>=cut
        def record(name,arm,s,base,nt,ni,plain=False,independent=False):
            g = views[arm].loc[ids]
            ok = g.usable.to_numpy().copy()
            if base is not None:
                assert np.array_equal(np.isfinite(base[:,0]),ok)
                b = base.copy()
                b[~ok] = 1/3
            else:
                prior = np.bincount(Y[tr],minlength=3)/len(tr)
                b = np.tile(prior,(n,1))
            ca,thx = ca0[ok[ca0]],th0[ok[th0]]
            score = (s-s[ca].mean(0))/np.maximum(s[ca].std(0),.05)
            val,coef = (b,np.zeros(7)) if plain else calibrate(b,g.rate.to_numpy(bool),s,ca,y[ca])
            assert np.isfinite(val).all() and np.isfinite(s).all()
            fpr,joint = thresholds(val[thx,2],y[thx])
            # This override uses uncalibrated head margins only. The H cutoff is inherited.
            safe = score.min(1)
            pool = np.r_[ca,thx]
            neg = pool[(y[pool]!=2)&~ha[pool]]
            limit = safe[neg].max()
            a = np.full((n,12),np.nan)
            a[:,3:6] = -1
            a[ok,:3] = val[ok]
            for j,c in enumerate([cut,fpr,joint]):
                a[ok,3+j] = np.where(val[ok,2]>=c,2,val[ok,1]>val[ok,0])
            a[ok,6:9] = score[ok]
            a[ok,9] = safe[ok]
            a[:,10] = ha | (ok & (safe>limit))
            a[ok,11] = safe[ok]-limit
            results.setdefault(name,np.full_like(a,np.nan))[te] = a[te]
            fit_rows.append(dict(fold=k,model=name,arm=arm,train=nt,ibc=ni,cal=len(ca),
                cal_ibc=sum(y[ca]==2),threshold=len(thx),threshold_ibc=sum(y[thx]==2),
                negatives=len(neg),max_negative=limit,frozen=cut,fpr=fpr,joint=joint,
                **dict(zip(['cc0','within0','rate_cc','rate_within','cc','within','direct'],coef))))
        def trainset(arm,extra):
            idx = np.flatnonzero(extra)
            return np.vstack([xdata(arm,h.index[tr]),xdata(arm,u.index[idx])]),np.r_[Y[tr],sy[idx]]
        if quantum:
            from quantum import compare
            train,lab = trainset('H',np.ones(len(u),bool))
            for name,s in compare(train,lab,xdata('H',ids),k,shot_rows,out):
                record(name,'H',s,hb,len(lab),sum(lab==2))
        else:
            record('H','H',np.zeros_like(hb),hb,len(tr),sum(Y[tr]==2),plain=True)
            for tag,extra in [('native',np.zeros(len(u),bool)),('spectra',u.strict.values),
                              ('expanded',np.ones(len(u),bool))]:
                train,lab = trainset('H',extra)
                arms = ['H'] if tag!='expanded' else ['H','direct','pair4','decline']
                pred = classifier(train,lab,np.vstack([xdata(a,ids) for a in arms]),seed+k*19)
                for arm,s in zip(arms,np.split(pred,len(arms))):
                    args = len(lab),sum(lab==2)
                    if arm=='H':
                        record(tag,arm,s,hb,*args)
                    if tag=='expanded':
                        record('shape_'+arm,arm,s,None,*args)
                        if arm=='direct':
                            record('hybrid_direct',arm,s,prob[vi[arm]],*args)
            for arm in ('all30','all90'):
                train,lab = trainset(arm,np.ones(len(u),bool))
                s = classifier(train,lab,xdata(arm,ids),seed+k*19)
                args = len(lab),sum(lab==2)
                record('shape_'+arm,arm,s,None,*args)
                record('hybrid_'+arm,arm,s,prob[vi[arm]],*args)
                record('control_'+arm,arm,np.zeros_like(hb),prob[vi[arm]],*args,plain=True)
            for arm in ['H','all90']:
                # Physical template likelihood ratios are independent of fitted shape models.
                g = views[arm].loc[ids]
                raw = g[['sed_cc','sed_ii','sed_rest']].to_numpy()
                s = np.nan_to_num(raw).clip(-15,15)
                record('template_'+arm,arm,s,prob[vi[arm]],0,0)
        print('Finished rotation',k,'quantum' if quantum else 'classical',flush=True)
    assert np.all(seen==1)
    assert all(np.isfinite(a[:,10]).all() for a in results.values())
    tag = 'quantum' if quantum else 'classical'
    np.savez_compressed(out/(tag+'.npz'),ids=ids,**results)
    pd.DataFrame(fit_rows).to_csv(out/(tag+'_fits.csv'),index=False)
    if quantum:
        pd.DataFrame(shot_rows).to_csv(out/'alignment.csv',index=False)
    else:
        prior = np.load(K/'pred.npz')
        assert np.array_equal(ids,prior['ids'])
        for arm in ['H','all30','all90']:
            key = 'H' if arm=='H' else 'control_'+arm
            np.testing.assert_allclose(results[key][:,:4],prior[arm],atol=1.e-8,equal_nan=True)


if __name__=='__main__':
    from sample import D
    import sys
    fit(D/'results','--quantum' in sys.argv)
