"""Independently check physical projections, splits, all score bundles, cutoffs and release gates."""
from base_g import *
from scipy.special import log_ndtr,logsumexp
from sklearn.metrics import average_precision_score
from edges_g import project
from inference_f import weights
BOUNDS={'recall':(.6,1),'precision_083':(.70,1),'AP':(.65,1),'macro_F1':(.80,1),
        'loss':(.60,-1),'balanced':(.65,-1),'FPR':(.04,-1),'low':(.60,1)}

def numeric(d,l,t,m,v):
    dt,b,f,err=d.T;peak=max(f.max(),1.)
    def lookup(arr,days,band):
        return np.array([np.interp(day,t,arr[int(i)],left=0.,right=np.nan) for day,i in zip(days,band)])
    obs=np.empty((8,2,25))
    for j,k in enumerate(np.arange(-24,25,2)):
        x=lookup(m,dt-k,b);u=lookup(v,dt-k,b)
        lt,lb,limit=l.T
        flux=lookup(m,lt-k,lb)
        for tie,noise,scatter in itertools.product(range(2),repeat=3):
            w=1/((err if noise else np.full_like(err,np.median(err)))**2+(.1*peak)**2)
            def scale(sel):
                return np.clip(np.dot((w*f)[sel],x[sel])/(np.dot((w*x)[sel],x[sel])+1e-12),0,4*peak)
            amp=np.array([scale((b==i)|bool(tie)) for i in (0,1)])
            a=amp[b.astype(int)]
            var=1+scatter*w*a**2*u
            z=-.5*np.sum(w*(f-a*x)**2/var+np.log(var))
            cutoff=5.-amp[lb.astype(int)]*5*flux/limit
            penalty=np.where(cutoff>5,0,np.where(cutoff< -9,-44,log_ndtr(cutoff))).sum()
            obs[tie*4+noise*2+scatter,:,j]=np.maximum(-200,[z,z+penalty])
    return np.stack([obs.max(2),logsumexp(obs,axis=2)-np.log(25)],axis=1).ravel()

def pair_auc(t,score,w):
    neg=np.flatnonzero(t==0);pos=np.flatnonzero(t==1)
    neg=neg[np.argsort(score[neg])];s=score[neg]
    l=np.searchsorted(s,score[pos],side='left');r=np.searchsorted(s,score[pos],side='right')
    c=np.c_[np.zeros(len(w)),np.cumsum(w[:,neg],axis=1)]
    return ((c[:,l]+c[:,r])*w[:,pos]).sum(1)/2/c[:,-1]/w[:,pos].sum(1)

def diagnostics(h,y,sp,ref):
    f=np.load(D/'fixed.npz');r=np.load(D/'repair_fixed.npz')
    variants={'frozen':ref,MAIN:f[MAIN],'no_limits':f['b1111011'],'prior_only':r['prior_only'],'joint_odds':r['joint_odds'],
              'retain_Ia':r['retain_Ia'],'retain_II':r['retain_II'],'self1':f['self1'],'proto1':f['proto1']}
    w=weights(y[sp]);rows=[];transition=[];ix=np.flatnonzero(sp);ok=ref[ix,3]>=0
    for j,name in enumerate(['Ia','II']):
        mask=ok&(y[ix]!=1-j);u=ix[mask];t=(y[u]==2).astype(int)
        for key,v in variants.items():
            p=v[u,2]/(v[u,2]+v[u,j])
            ca=pair_auc(t,p,w[:,mask])
            assert np.isclose(ca[0],auc(t,p))
            if key=='frozen':base=ca
            delta=ca-base;lo,hi=np.quantile(delta[1:],[.025,.975])
            rows.append(dict(key=key,competitor=name,AUC=ca[0],delta=delta[0],lo=lo,hi=hi))
    table(rows,'pair_auc')
    for key,v in variants.items():
        for j,name in enumerate(B.cls):
            use=sp&(y==j);a=ref[:,3]==2;b=v[:,3]==2
            transition.append(dict(key=key,truth=name,kept=sum(use&a&b),gained=sum(use&~a&b),lost=sum(use&a&~b)))
    table(transition,'changes')
    # Equal-sized retrospective queues. Same number per fold as the frozen classifier's alerts.
    rows=[]
    for key,v in variants.items():
        ids=[]
        for k in range(5):
            u=ix[ok&(h.fold.to_numpy()[sp]==k)]
            take=sum(ref[u,3]==2)
            order=np.lexsort((h.index.to_numpy(str)[u],-v[u,2]))
            ids.extend(u[order[:take]])
        rows.append(dict(key=key,alerts=len(ids),TP=sum(y[ids]==2),FP=sum(y[ids]!=2)))
    print(table(rows,'equal_budget').to_string(index=False))

def audit():
    check();h,y,sp,ref=load();q=np.load(D/'queries.npz');p=np.load(D/'profiles.npz')
    d,n,l,nl,ok=[q[s] for s in ['d','count','lim','nl','ok']]
    assert np.array_equal(h.index[sp],q['ids']) and np.array_equal(h.index[p['parent']],p['ids'])
    assert np.array_equal(ok,ref[sp,3]>=0) and np.array_equal(p['parent'],np.flatnonzero(~sp))
    assert n.min()>=1 and n.max()<=7 and nl.max()<=8 and max(d[:,:,0].max(),l[:,:,0].max())+24<120
    assert np.isfinite(p['mean']).all() and (p['var']>=0).all()
    seen=[];counts=0;means=p['mean'];var=p['var']
    for k in range(5):
        a=np.load(D/f'edges{k}.npz');tr=roles(h,k)[0];tr=tr[~sp[tr]]
        ts,ca,th,te=local_roles(h,sp,ok,k);idx=np.r_[ca,th,te];seen.extend(te)
        assert np.array_equal(a['tr'],tr) and np.array_equal(a['idx'],idx)
        assert not np.isin(tr,np.flatnonzero(sp)[np.r_[ts,idx]]).any()
        assert np.array_equal(np.load(D/f'learn{k}.npz')['idx'],idx)
        assert (a['ess']>=.99999).all() and (a['ess']<=np.bincount(y[tr])+1e-6).all()
        # Independently reconstruct one reference per class from the numerical curves.
        cols=[np.flatnonzero(y[tr]==j)[0] for j in range(3)]
        z=np.searchsorted(p['parent'],tr[cols]);m=means[z];v=var[z]
        for row in [0,len(ca),len(ca)+len(th),len(idx)-1]:
            i=idx[row];w=project(d[i],n[i],l[i],nl[i],m,v,False)
            expected=np.array([numeric(d[i,:n[i]],l[i,:nl[i]],p['times'],mu,s) for mu,s in zip(m,v)])
            np.testing.assert_allclose(w,expected,rtol=1e-5,atol=2e-5)
            np.testing.assert_allclose(w[:,-1],a['primary'][row,cols],rtol=1e-6)
            counts+=w.size
    assert sorted(seen)==np.flatnonzero(ok).tolist()
    np.testing.assert_allclose(np.load(D/'influence.npz')['primary'][ok],np.load(D/'fixed.npz')[MAIN][sp][ok,:3])
    allgood=ref[:,3]>=0;passed=0;total=0;checks=[]
    for prefix,fn,cutfn,size in [('', 'metrics','thresholds',158),('repair_','repairs','repair_thresholds',8)]:
        metrics=pd.read_csv(D/(fn+'.csv')).set_index(['rule','key','group'])
        cuts=pd.read_csv(D/(cutfn+'.csv'),float_precision='round_trip').rename(columns={'threshold':'cut'}).set_index(['rule','key','fold'])
        assert len(metrics)==size*6 and metrics.index.is_unique and cuts.index.is_unique and len(cuts)==size*15
        for rule in ['fixed','pooled','sparse']:
            pack=np.load(D/(prefix+rule+'.npz'));assert np.array_equal(pack['ids'],h.index)
            keys=set(pack.files)-{'ids'};assert len(keys)==size
            if not prefix:assert set(TRIALS)<=keys
            for key in sorted(keys):
                a=pack[key];assert np.array_equal(allgood,a[:,3]>=0) and np.array_equal(allgood,np.isfinite(a[:,:3]).all(1))
                assert a[allgood,:3].min()>=0
                np.testing.assert_allclose(a[allgood,:3].sum(1),1.)
                np.testing.assert_allclose(a[~sp,:3],ref[~sp,:3])
                if rule!='pooled':np.testing.assert_array_equal(a[~sp,3],ref[~sp,3])
                if key in ['retain_Ia',MAIN]:np.testing.assert_allclose(a[allgood,0],ref[allgood,0],atol=1e-8)
                if key=='retain_II':np.testing.assert_allclose(a[allgood,1],ref[allgood,1],atol=1e-8)
                co=np.array([cuts.at[(rule,key,k),'cut'] for k in range(5)])
                sel=allgood if rule=='pooled' else allgood&sp
                np.testing.assert_array_equal(a[sel,3],decide(a[sel,:3],co[h.fold.to_numpy()[sel]])[:,3])
                for group,sel in [('sparse',sp),('combined',np.ones(len(h),bool))]:
                    row=metrics.loc[(rule,key,group)];good=allgood&sel;d0=a[:,3];t=y==2
                    assert row.TP==sum(sel&t&(d0==2)) and row.FP==sum(sel&~t&(d0==2))
                    assert row.supported==sum(good) and row.enrolled==sum(sel)
                    assert np.isclose(row.recall,row.TP/sum(sel&t)) and np.isclose(row.FPR,row.FP/sum(sel&~t))
                    assert np.isclose(row.AP,average_precision_score(t[good],a[good,2]))
                    assert np.isclose(row.low,low(t[good],a[good,2]))
                    assert np.isclose(row.macro_F1,np.mean([2*sum(sel&(d0==j)&(y==j))/(sum(sel&(d0==j))+sum(sel&(y==j))) for j in range(3)]))
                    gates={s:bool(np.isfinite(row[s]) and (row[s]-bound)*sign>=0) for s,(bound,sign) in BOUNDS.items()}
                    full=sum(sel)==sum(good)
                    assert row.gates==sum(gates.values()) and row.passes==(full and all(gates.values()))
                    checks.append(dict(study=fn,rule=rule,key=key,group=group,**gates,full=full,passed=row.passes))
                    passed+=int(row.passes);total+=1
        print('Checked',fn,len(metrics),flush=True)
    table(checks,'gate_checks')
    main=pd.read_csv(D/'main_intervals.csv')
    factor=pd.read_csv(D/'factorial.csv').query("rule=='fixed' and group=='sparse'").set_index('term')
    assert len(factor)==127 and len(main)==70
    for r in main.itertuples():assert np.isclose(r.delta,factor.at[r.factor,r.endpoint])
    diagnostics(h,y,sp,ref)
    pc=pd.read_csv(D/'paired_checks.csv');assert not pc.all_paired.any() and passed==0
    assert len(pd.read_csv(D/'stress.csv'))==12 and len(pd.read_csv(D/'shuffle.csv'))==200
    state=dict(status='V11 CLOSED',inputs='historical development only',primary=MAIN,independent_edge_recomputations=counts,
        factorial=128,other_comparisons=30,followup_new_policies=6,followup_repeat_controls=2,score_policy_population_rows=total,
        passed=passed,paired_rows=len(pc),all_paired_passed=int(pc.all_paired.sum()),supported=int(ok.sum()),sparse=int(sp.sum()),
        required_independent_Ibc=100,qualification_cases_added=0,activated=False)
    (D/'status.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8');print(state)
if __name__=='__main__':audit()
