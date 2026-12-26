"""Supplementary out-of-fold expansion using independent-source historical parents. No archive scoring or selection."""
from report_s import *
import experiment as E
from concurrent.futures import ThreadPoolExecutor
X=R/'extension';X.mkdir(exist_ok=True)
def init():
    global h,y,q,x,n,cov
    E.init()
    C.verify(R/'outside_seal.json')
    u=df(R/'outside_admission.csv').query("reason=='admitted'").copy()
    u['quality']=u.quality.eq(True)
    u['year']=u.year.astype(int)
    u['origin']='new_spectra';u['original']=False;u['old']=False
    u['fold']=-1;u['calibration']=False
    rng=np.random.default_rng(101665)
    for _,v in u.groupby(['quality','truth']):
        ids0=rng.permutation(v.index)
        u.loc[ids0,'fold']=(np.arange(len(v))+rng.integers(5))%5
        u.loc[ids0,'calibration']=rng.integers(0,2,len(v)).astype(bool)
    cols=['parent','ra','dec','MWEBV','truth','subtype','trigger','year','diffmaglim','med_depth','first_band','nights','span','balance','peak_mag','peak_snr','quality','origin','old','original','fold','calibration','bound','spec_obs','spec_record','classification_receipt_mjd']
    h=pd.concat([E.h[cols].assign(source='BTSbot'),u[cols].assign(source='ALeRCE')],axis=0)
    n=len(E.h)
    assert h.index.is_unique and h.parent.is_unique and not B.veto(u,E.h).any()
    assert not B.veto(u,E.old.assign(aliases=E.old.index+'|'+E.old.parent)).any()
    assert not B.veto(u,B.protected()).any()
    assert (cKDTree(B.sky(h)).query(B.sky(h),k=2)[0][:,1]>B.LIMIT).all()
    y=h.truth.map(B.codes).to_numpy(int);q=h.quality.values
    with np.load(R/'outside_gr.npz') as a:
        assert np.array_equal(a['ids'],u.index)
        x=np.vstack([E.x,a['gr']])
    # Only nuisance variables available for both instruments enter common balancing.
    cov=np.column_stack([h.year.values-2018,np.digitize(h.diffmaglim,[19,19.5,20,20.5,21]),np.digitize(h.med_depth,[19.5,20,20.5]),
        np.digitize(h.nights,[4,7,11,16]),np.digitize(h.balance,[.05,.25,.4]),np.digitize(h.span,[8,20,40,65]),h.first_band]).astype(int)
    assert np.isfinite(cov).all()
def make():
    init()
    print(pd.crosstab([h.source,h.quality],h.truth),flush=True)
    dump_frame(h,'joint_parents.csv')
    np.savez_compressed(R/'joint_gr.npz',ids=h.index.to_numpy(str),gr=x)
    C.lock(R/'joint_seal.json',[P/'extension.py',R/'design_seal.json',R/'forecast_seal.json',R/'outside_seal.json',R/'joint_parents.csv',R/'joint_gr.npz'])
def run(rep):
    k=rep%5
    tr,ca,th,ix=roles(h,k)
    base=rep<5
    rng=np.random.default_rng(101676+rep)
    def bag0(a):
        return a if base else np.sort(np.concatenate([rng.choice(a[s],len(s)) for s in h.iloc[a].groupby(['origin','truth','quality','fold']).indices.values()]))
    tr=bag0(tr);ix=bag0(ix)
    # Keep calibration and threshold parents fixed to the first frame in both branches.
    ca=bag0(ca[ca<n]);th=bag0(th[th<n])
    splitcheck([tr,ca,th,ix])
    v=np.r_[ca,th,ix]
    tags=['uniform','expanded','expanded_balance']+(['additional_sparse','source_guard'] if base else [])
    pred={};pars=[]
    for name in tags:
        use=tr
        if name=='uniform':use=tr[tr<n]
        if name=='additional_sparse':use=tr[(tr<n)|~q[tr]]
        truth=y[use]
        w=1/np.sqrt(np.bincount(truth)[truth])
        if name=='expanded_balance':
            for c in range(3):
                j=~q[use]&(truth==c)
                adj=rake(np.ones(j.sum()),cov[use[j]],cov[use[~q[use]]])
                w[j]*=adj/adj.mean()
        if name=='source_guard':
            j=use>=n
            w[j]*=.5
            w*=(np.sqrt(np.bincount(truth))/np.bincount(truth,weights=w))[truth]
        w/=w.mean()
        cl=T.fitmodel('lgb',x,y,use,w,105061+k if base else 109000+rep,False)
        raw=T.forecast(cl,x[v])
        p=T.calibrate(raw,y[v],q[v],len(ca),len(th),0)
        pred[name]=E.score(raw[-len(ix):],p)
        pars.append(p)
    if base:
        with np.load(F/f'outer{k}.npz') as b:
            assert np.array_equal(ix[ix<n],b['ix'])
            assert np.allclose(pred['uniform'][ix<n],b['uniform'],equal_nan=True,atol=1.e-9)
    np.savez_compressed(X/f'rot{rep:02}.npz',tr=tr,ca=ca,th=th,ix=ix,names=tags,params=pars,**pred)
    if rep%5==4:print(rep+1,'paired rotations completed',flush=True)
def summarize():
    C.verify(R/'joint_seal.json')
    out={};rows=[];seen=[]
    groups=dict(combined=np.ones(len(h),bool),sparse=~q,main_sparse=(np.arange(len(h))<n)&~q,outside_sparse=(np.arange(len(h))>=n)&~q,
                 shared_sparse=~q&h.old.values,well=q)
    for rep in range(30):
        with np.load(X/f'rot{rep:02}.npz') as a:
            j=a['ix']
            splitcheck([a['tr'],a['ca'],a['th'],j])
            if rep<5:
                seen.extend(j.tolist())
                for key in a['names']:out.setdefault(str(key),np.full((len(h),4),np.nan))[j]=a[key]
            else:
                for name in ['combined','sparse','main_sparse','outside_sparse']:
                    u=groups[name][j]
                    vals={k:metric(y[j[u]],a[k][u]) for k in a['names']}
                    for key in ['expanded','expanded_balance']:
                        rows.append(dict(rep=rep-5,group=name,key=key,**{f:vals[key][f]-vals['uniform'][f] for f in ['AP','recall','low','FPR','loss','balanced']}))
    assert sorted(seen)==list(range(len(h)))
    pd.DataFrame(rows).to_csv(R/'joint_refits.csv',index=False)
    metrics=evaluate_frame('joint',h,y,out,groups)
    paired=[]
    for name in ['combined','sparse','main_sparse','outside_sparse']:
        paired+=draws(y,out,groups[name],'joint_'+name,list(out),False)
    pd.DataFrame(paired).to_csv(R/'joint_paired.csv',index=False)
    print(metrics.query("group=='sparse'")[['key','enrolled','Ibc','TP','FP','AP','recall','gates']].round(4).to_string(index=False))
if __name__=='__main__':
    make()
    with ThreadPoolExecutor(2) as w:list(w.map(run,range(30)))
    summarize()
