"""Post-study development-only controls. These do not revise any policy, threshold, seal or archive comparison."""
from evaluate_d import *
from concurrent.futures import ThreadPoolExecutor
def check_split(h,y,a,k):
    tr,ca,th,ix=T.roles(h,k)
    with np.load(O/f'outer_{k}.npz') as b:
        u,w=b['preserveFalse_train'],b['preserveFalse_weight']
    assert np.isin(u,tr).all()
    ok=np.isfinite(a[:,:68]).any(axis=1)
    ca=ca[ok[ca]];th=th[ok[th]]
    v=np.r_[ca,th,ix]
    clf=T.fitmodel('lgb',a,y,u,w,105061+k,False)
    raw=T.forecast(clf,a[v])
    par=T.calibrate(raw,y[v],h.Q_D.values[v],len(ca),len(th),0)
    return ix,score(raw[-len(ix):],ok[ix],par)
def frontier(y,arr):
    # The best tied-score threshold in hindsight is an upper bound. Never a deployable cutoff.
    ok=arr[:,3]>=0
    p=arr[ok,2]
    j=np.argsort(-p,kind='stable');end=np.r_[np.diff(p[j])!=0,True]
    tp=np.cumsum(y[ok][j]==2)[end];fp=np.cumsum(y[ok][j]!=2)[end]
    rec=tp/sum(y==2);fpr=fp/sum(y!=2)
    prec=.083*rec/(.083*rec+.917*fpr)
    return dict(best_at_02=np.max(rec[fpr<=.02],initial=0),best_at_both=np.max(rec[(fpr<=.02)&(prec>=.70)],initial=0),
                best_at_gate=np.max(rec[(fpr<=.04)&(prec>=.70)],initial=0),
                min_fpr_for_60=np.min(fpr[rec>=.60],initial=np.inf),best_precision_at_60=np.max(prec[rec>=.60],initial=0))
def main():
    C.verify(R/'plan.json');C.verify(R/'forecast_seal.json')
    h,x,a,z=load_meta();n=len(h)
    y=h.truth.map(B.codes).to_numpy(int)
    with np.load(R/'main.npz') as b:g=b['gr'][:n];e=b['extra'][:n];ok=b['ok'][:n]
    assert np.array_equal(ok,np.isfinite(g).any(1))
    masks=np.isfinite(e)
    cadence=e.copy()
    value=[i for i in range(24) if i%12 not in (0,2,3)]
    cadence[:,value]=np.where(masks[:,value],1.,np.nan)
    tests={'original_extra':e,'pattern_only':masks.astype('f4'),'cadence_only':cadence}
    # Condition on pre-existing source, quality, fold and calibration role. Keep every measured/missing slot.
    groups=h.groupby(['source','Q_D','fold','calibration','dated']).indices
    for draw in range(4):
        rng=np.random.default_rng(102802+draw);u=e.copy()
        for ix in groups.values():
            for col in value:
                usable=ix[masks[ix,col]]
                u[usable,col]=e[rng.permutation(usable),col]
        assert np.array_equal(np.isfinite(u),masks)
        tests['permuted_'+str(draw)]=u
    strict=np.full_like(e,np.nan);strict_n=np.zeros(n,int);old_n=np.zeros(n,int)
    for i,(d,add,_,_,first,_) in enumerate(joblib.load(R/'observations.joblib')[:n]):
        if not ok[i] or not len(add):continue
        # Harsher timing control. Ignore every night already represented and every pre-trigger point.
        use=(add[:,0]>=first)&~np.isin(np.floor(add[:,0]),np.floor(d[:,0]))
        old_n[i]=len(add);strict_n[i]=sum(use)
        if use.any():strict[i]=photometry(d,add[use])
    tests['post_trigger_novel_nights']=strict
    print('Strict exposures',sum(strict_n),'of',sum(old_n),'for',sum(strict_n>0),'parents',flush=True)
    preds={k:np.full((n,4),np.nan) for k in tests}
    def job(task):
        name,k=task
        arr=np.column_stack([g,tests[name]])
        ix,val=check_split(h,y,arr,k)
        preds[name][ix]=val
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(job,[(name,k) for name in tests for k in range(5)]))
    base={k:np.empty((n,4)) for k in ['gr','extra',FULL,'host','routed','extra_forced_limit']}
    for k in range(5):
        with np.load(O/f'outer_{k}.npz') as b:
            for key in base:base[key][b['ids']]=b[key]
    assert np.allclose(base['extra'],preds.pop('original_extra'),atol=1.e-10,equal_nan=True)
    np.savez_compressed(R/'controls.npz',ids=h.index.to_numpy(str),strict_count=strict_n,**preds)
    rows=[]
    for name,q in [('original',h.original.values),('well_original',(h.Q_D&h.original).values),('sparse',~h.Q_D.values),
                   ('sparse_original',(h.original&~h.Q_D).values),('combined',h.clean.values)]:
        for tag,val in {**base,**preds}.items():
            rows.append(dict(key=tag,group=name,**metric(y[q],val[q]),**frontier(y[q],val[q])))
    result=pd.DataFrame(rows)
    result.to_csv(R/'diagnostics.csv',index=False)
    print(result.query("group=='original'")[['key','TP','FP','AP','low','best_at_gate','min_fpr_for_60']].round(4).to_string(index=False))
if __name__=='__main__':main()
