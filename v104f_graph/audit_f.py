"""Evidence integrity, referral diagnostics and fail-closed V11 eligibility."""
from graph_f import *
from scipy.stats import binomtest
def audit():
    h,y,sp,ref=load();ok=ref[:,3]>=0;hs=h[sp];t=y[sp]==2;mask=ok[sp];n=len(hs)
    tab=pd.read_csv(P/'metrics.csv');cuts=pd.read_csv(P/'cutoffs.csv',float_precision='round_trip')
    assert digest(P/'design.json')==(P/'plan.sha256').read_text().strip()
    assert len(tab)==516 and not tab.passes.any()
    assert not tab.duplicated(['key','cut_rule','group']).any()
    seen=[];disagree=np.full(n,np.nan);quality=disagree.copy();messages=disagree.copy()
    for k in range(5):
        a=np.load(P/f'primary{k}.npz')
        tr,ca,th,te=local_roles(h,sp,mask,k);seen.extend(te)
        assert np.array_equal(np.r_[ca,th,te],a['idx'])
        j=len(ca)+len(th)
        raw=a['member'][:,j:];norm=raw/raw.sum(2,keepdims=True)
        disagree[te]=norm[:,:,2].std(axis=0)
        # Confidence scales of physically measurable colour and shape, available before labels.
        rel=a['inputs'][2,:,20:30]
        quality[te]=np.sqrt(rel[:,[0,1,9]].max(1)*rel[:,[4,5,7,8]].max(1))
        messages[te]=a['inputs'][2,:,40:50].mean(1)
        assert (a['inputs'][:,:,40:50]>=0).all() and (a['inputs'][:,:,40:50]<=1).all()
        assert (np.abs(a['inputs'][:,:,:10])<=4.).all()
    assert sorted(seen)==np.flatnonzero(mask).tolist()
    assert np.array_equal(mask,np.isfinite(disagree))
    gates={'recall':(.60,1),'precision_083':(.70,1),'AP':(.65,1),'macro_F1':(.80,1),'loss':(.60,-1),'balanced':(.65,-1),'FPR':(.04,-1),'low':(.60,1)}
    gate_summary=[];passes=[]
    for rule in ['sparse','pooled']:
        bundle=np.load(P/(rule+'_oof.npz'))
        assert np.array_equal(bundle['ids'],h.index)
        assert set(trial_names())<=set(bundle.files)
        for key in (set(bundle.files)-{'ids'}):
            a=bundle[key]
            assert np.array_equal(ok,np.isfinite(a[:,:3]).all(1)) and np.array_equal(ok,a[:,3]>=0)
            np.testing.assert_allclose(a[ok,:3].sum(1),1.)
            if key!='actual':
                c=cuts[(cuts.key==key)&(cuts.rule==rule)].sort_values('fold')
                assert len(c)==5
                check=ok&sp if rule=='sparse' else ok
                np.testing.assert_array_equal(a[check,3],decide(a[check,:3],c.cut.to_numpy()[h.fold.to_numpy()[check]])[:,3])
            else:np.testing.assert_allclose(a,ref,equal_nan=True)
            for group,sel in [('sparse',sp),('combined',np.ones(len(y),bool))]:
                r=tab[(tab.key==key)&(tab.cut_rule==rule)&(tab.group==group)].iloc[0]
                assert int(r.TP)==sum(sel&(a[:,3]==2)&(y==2)) and int(r.FP)==sum(sel&(a[:,3]==2)&(y!=2))
                good=ok&sel
                assert np.isclose(r.AP,ap(y[good]==2,a[good,2])) and np.isclose(r.low,low(y[good]==2,a[good,2]))
                tests={g:bool(np.isfinite(r[g]) and (r[g]-bound)*sign>=0) for g,(bound,sign) in gates.items()}
                assert r.gates==sum(tests.values())
                gate_summary.append(dict(key=key,rule=rule,group=group,**tests,full_support=r.supported==r.enrolled,passed=all(tests.values()) and r.supported==r.enrolled))
    save(gate_summary,'gate_checks')
    for g in ['sparse','combined']:
        assert not any(row['passed'] for row in gate_summary if row['group']==g)
    pairs=pd.read_csv(P/'paired.csv')
    for (rule,group,key),df in pairs[pairs.reference=='actual'].groupby(['rule','group','key']):
        w=df.set_index('endpoint')
        row=dict(rule=rule,group=group,key=key)
        for endpoint in ['recall','AP']:
            row[endpoint+'_gain']=bool(w.at[endpoint,'delta']>=.01 and w.at[endpoint,'lo']>0)
        for endpoint in ['AP','low']:row[endpoint+'_noninferior']=bool(w.at[endpoint,'lo']>=-.01)
        for endpoint in ['loss','balanced','ECE']:row[endpoint+'_safe']=bool(w.at[endpoint,'hi']<=(.01 if endpoint=='ECE' else .025))
        row['all_paired']=all(list(row.values())[3:]);passes.append(row)
    save(passes,'paired_checks')
    # A fixed review budget (top 10% per fold) judged against an equal-sized score-only queue.
    # These are simulated candidate lists, never re-labelled classifications.
    v=np.load(P/'pooled_oof.npz')[MAIN][sp]
    referrals=[]
    for name,score in [('p_Ibc',v[:,2]),('seed_disagreement',disagree),('weak_measurements',-quality),('low_neighbor_support',-messages),('entropy',-np.sum(v[:,:3]*np.log(v[:,:3].clip(1e-10)),axis=1))]:
        q=np.zeros(n,bool)
        for k in range(5):
            idx=np.flatnonzero(mask&(hs.fold.to_numpy()==k))
            order=np.lexsort((hs.index.values[idx].astype(str),-score[idx]))
            q[idx[order[:len(idx)//10]]]=True
        referrals.append(dict(strategy=name,reviewed=sum(q),Ibc=sum(q&t),Ibc_missed_by_primary=sum(q&t&(v[:,3]!=2)),II=sum(q&(y[sp]==1)),incorrect_decisions=sum(q&(v[:,3]!=y[sp]))))
    print(save(referrals,'referral').to_string(index=False))
    # Check the implementation with artificial missingness and a held-out perturbation.
    rng=np.random.default_rng(983);z=rng.normal(size=(70,10));u=np.tile(TOL,(70,1));x=np.zeros((70,121))
    tr=np.arange(50);z[63,:]=np.nan;u[63,:]=np.nan
    a,stats=inputs(z,u,x,tr,1,1,1,1)
    assert not a[:,63,30:].any()
    z[65,:]+=50
    b,_=inputs(z,u,x,tr,1,1,1,1)
    np.testing.assert_allclose(a[:,:65],b[:,:65])
    w=u.copy();w[61]*=1.e5
    c,_=inputs(z,w,x,tr,1,1,1,1)
    assert np.max(c[:,61,40:])<1.e-6
    # Full root and baseline history guard.
    prior=pd.read_csv(ROOT/'paper_diagnostics/graph_study/neighbors.csv').set_index('model').loc['all_independent']
    saved=np.load(ROOT/'paper_diagnostics/graph_study/neighbors.npz')
    from sklearn.metrics import f1_score
    assert np.isclose(prior.macro_argmax,f1_score(saved['y'],saved['all_independent'].argmax(1),average='macro'))
    note=dict(status='V11 CLOSED',inputs='historical development only',primary=MAIN,unique_score_rules=int(tab.key.nunique()),
      factorial=64,score_policy_population_rows=len(tab),passed=0,paired_rows=len(passes),all_paired_passed=sum(t['all_paired'] for t in passes),
      required_independent_Ibc=100,qualification_cases_added=0,
      corrected_prior_all_independent_argmax_macro=float(prior.macro_argmax),prior_transferred_macro=float(prior.transfer_macro),
      ordinal='No automatic promotion or activation. Require original paired and independent gates and complete support.')
    (P/'status.json').write_text(json.dumps(note,indent=2)+'\n',encoding='utf-8');print(note)
if __name__=='__main__':audit()
