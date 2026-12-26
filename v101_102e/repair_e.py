"""Controlled change of only the conditional Ibc vs Ia learner on PRE-D development parents."""
from base_e import *
from sklearn.metrics import average_precision_score
def repair():
    U.init();y=K.y[:U.N];n=len(y);sp=~K.q
    a=U.read(C.C/'results/replay_inputs.npz')
    assert np.array_equal(K.ids[:n][sp],a['ids'][:sp.sum()])
    assert not set(read('merged/requests').index)&set(K.ids)
    assert not set(C.dload('observations').index)&set(K.ids)
    base=K.features['pair_corrected'][:n]
    def matrix(mode):
        x=base.copy();x[sp]=a['x'][a['modes'].tolist().index(mode),:sum(sp)]
        return x
    x=matrix('guard');o=matrix('ordinary')
    ok=np.isfinite(x).any(1);oo=np.isfinite(o).any(1)
    assert not np.any(oo&~ok)
    arms=['frozen','cal_only','matched','mixed','paired']
    out={key:np.full((n,4),np.nan) for key in arms};trace=[];seen=np.zeros(n,int)
    def fit(tr,kind,k):
        # Weight sum per parent is unchanged when two different examples are retained.
        t=tr[y[tr]!=1];w=1/np.sqrt(np.bincount(y[t],minlength=3)[y[t]])
        xx=x[t].copy();xx[~ok[t]]=base[t[~ok[t]]]
        vv=base if kind=='mixed' else o
        add=(sp[t]&ok[t]&(oo[t] if kind=='paired' else True)) if kind!='matched' else np.zeros(len(t),bool)
        first=np.where(add,w/2,w)
        ww=np.r_[first,w[add]/2]
        assert np.isclose(ww.sum(),w.sum())
        m=U.T.A.model('lgb',K.seed(k)+1)
        m.fit(np.vstack([xx,vv[t[add]]]),(y[np.r_[t,t[add]]]==2).astype(int),sample_weight=ww/w.mean())
        return m
    for k in range(5):
        s=K.roles(k);tr=s['train'];ca,th,ix=[s[u][ok[s[u]]] for u in ['cal','cut','test']]
        K.splitcheck([tr,ca,th,ix]);seen[s['test']]+=1
        pack=joblib.load(U.M/f'fit{k:02}.joblib');assert np.array_equal(pack['groups'][0],tr)
        f=pack['models'][0];order=np.r_[ca,th,ix];m=len(ca);r=m+len(th)
        h=f['flat'].predict_proba(x[order])[:,1]
        saved=U.read(U.F/f'fold{k:02}.npz');j=saved['keys'].tolist().index('conditional')
        for arm in arms:
            c=f['cond'] if arm in arms[:2] else fit(tr,arm,k)
            v=c.predict_proba(x[order])[:,1]
            p=np.column_stack([(1-v)*(1-h),h,v*(1-h)])
            raw=G.Y.raw3(p)
            if arm=='frozen':
                cv=U.T.predict(raw,0,2,saved['terms'][j,0,:,0].copy());cut=saved['cutoffs'][j]
            else:
                coef=U.T.fitcal(raw[:m],y[ca],np.ones(m,bool),0,2)
                cv=U.T.predict(raw,0,2,coef);cut=U.Z.operating(y[th],cv[m:r,2])['cut']
                assert U.Z.feasible(y[th],cv[m:r,2]>=cut)
            out[arm][ix]=G.Y.decide(cv[r:],cut)
            trace.append(dict(fold=k,arm=arm,train=len(tr),cal=len(ca),cut_n=len(th),test=len(ix),threshold=cut,closed=cut>1))
        print('Fold',k,len(ix),flush=True)
    test=seen==1
    assert seen.max()==1
    old=U.read(C.C/'results/calls.npz');z=old['conditional'][old['modes'].tolist().index('guard'),:sp.sum()]
    chk=(test&ok)[sp];np.testing.assert_allclose(out['frozen'][sp][chk],z[chk],atol=1e-8,rtol=0)
    rows=[];effects=[]
    for arm in out:
        assert np.array_equal(np.isfinite(out[arm][:,3]),test&ok)
        out[arm][~ok,3]=-1
    for label,mask in [('sparse',test&sp),('combined',test),('well',test&~sp)]:
        for k,v in out.items():
            a=U.metric(y[mask],v[mask]);rows.append(dict(group=label,arm=k,**a))
            if k=='frozen':continue
            b=mask&ok;truth=y[b]==2
            ps=out['frozen'][b,2];qs=v[b,2];rng=np.random.default_rng(100510)
            strata=[np.flatnonzero(y[b]==c) for c in range(3)]
            def ap(t,s):return average_precision_score(t,s)
            ds=[]
            for _ in range(1000):
                ix=np.concatenate([rng.choice(g,len(g)) for g in strata]);t=truth[ix]
                ds.append((ap(t,qs[ix])-ap(t,ps[ix]),(v[b,3][ix][t]==2).mean()-(out['frozen'][b,3][ix][t]==2).mean()))
            ar=np.array(ds)
            effects.append(dict(group=label,arm=k,common=sum(b),delta_AP=ap(truth,qs)-ap(truth,ps),AP_lo=np.quantile(ar[:,0],.005),AP_hi=np.quantile(ar[:,0],.995),
                recall_lo=np.quantile(ar[:,1],.025),recall_hi=np.quantile(ar[:,1],.975)))
    t=pd.DataFrame(rows);t.to_csv(R/'repair_metrics.csv',index=False);pd.DataFrame(trace).to_csv(R/'repair_folds.csv',index=False)
    pd.DataFrame(effects).to_csv(R/'repair_effects.csv',index=False)
    U.write(R/'repair_oof.npz',ids=np.array(K.ids[:n],str),test=test,sp=sp,ok=ok,y=y,**out)
    print(t[['group','arm','enrolled','supported','Ibc','TP','FP','AP','recall','precision_083','FPR','loss','gates']].head(10).round(4).to_string(index=False))
if __name__=='__main__':repair()
