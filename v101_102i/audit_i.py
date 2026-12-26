"""Check gates, intake, pairwise comparisons, and identical-volume referral queues."""
from base_i import *
from sklearn.metrics import average_precision_score,f1_score
def report():
    h,y,sp,ref=load();p=h[sp];t=y[sp];q=np.load(D/'timing.npz')
    bounds={'recall':(.6,1),'precision_083':(.7,1),'AP':(.65,1),'macro_F1':(.8,1),'loss':(.6,-1),'balanced':(.65,-1),'FPR':(.04,-1),'low':(.6,1)}
    tests=[];queues=[];frontiers=[]
    for file,pack in [('timing_metrics',q)]:
        assert np.array_equal(pack['ids'],p.index)
        for r in csv(file).to_dict('records'):
            tag=r.get('arm','');key=tag+'_'+r['key'] if tag else r['key']
            w=ref.copy();w[sp]=pack[key];sel=sp if r['group']=='sparse' else np.ones(len(y),bool)
            ok=sel&(w[:,3]>=0);a=w[ok,:3];truth=y[ok]==2
            assert np.isfinite(a).all() and (a>=0).all() and np.allclose(a.sum(1),1.)
            assert r['TP']==sum((y==2)&sel&(w[:,3]==2)) and r['FP']==sum((y!=2)&sel&(w[:,3]==2))
            assert np.isclose(r['macro_F1'],f1_score(y[sel],w[sel,3],labels=[0,1,2],average='macro'))
            assert np.isclose(r['AP'],average_precision_score(truth,a[:,2])) and np.isclose(r['low'],low(truth,a[:,2]))
            assert np.isclose(r['recall'],r['TP']/sum(sel&(y==2))) and np.isclose(r['FPR'],r['FP']/sum(sel&(y!=2)))
            assert r['supported']==sum(ok)
            crit={k:bool(np.isfinite(r[k]) and (r[k]-x)*sign>=0) for k,(x,sign) in bounds.items()}
            assert r['gates']==sum(crit.values()) and r['passes']==(all(crit.values()) and ok.sum()==sel.sum())
            tests.append(dict(study=file,key=key,group=r['group'],**crit,full=ok.sum()==sel.sum(),passed=r['passes']))
            if r['group']!='sparse':continue
            v=w[sp];ids=[]
            for k in range(5):
                ix=np.flatnonzero((p.fold.to_numpy()==k)&(v[:,3]>=0))
                n=sum((p.fold.to_numpy()==k)&(ref[sp,3]==2));ii=np.lexsort((p.index.to_numpy(str)[ix],-v[ix,2]))
                ids.extend(ix[ii[:n]])
            queues.append(dict(key=key,n=len(ids),TP=sum(t[ids]==2),FP=sum(t[ids]!=2)))
            ix=np.argsort(-a[:,2]);last=np.r_[np.diff(a[ix,2])!=0,True];tp=np.cumsum(truth[ix])[last];fp=np.cumsum(~truth[ix])[last]
            frontiers.append(dict(key=key,need=50,allowed=56,min_false=int(min(fp[tp>=50])),max_tp_4pct=int(max(tp[fp<=56],default=0)),max_tp_2pct=int(max(tp[fp<=.02*sum(~truth)],default=0))))
    gates=table(tests,'gates');table(queues,'review_budget');table(frontiers,'frontier')
    assert gates.passed.sum()==0 and len(gates)==76
    return gates

def checks():
    tests=[]
    for name in ['paired_timing','paired_ablation']:
        f=csv(name)
        for (key,base),v in f.groupby(['key','base']):
            q=v.set_index('endpoint');test={}
            for j in ['AP','recall']:test[j+'_gain']=q.at[j,'delta']>=.01 and q.at[j,'lo']>0
            for j in ['AP','low']:test[j+'_safe']=q.at[j,'lo']>=-.01
            for j in ['loss','balanced','ECE']:test[j+'_safe']=q.at[j,'hi']<=(.01 if j=='ECE' else .025)
            tests.append(dict(study=name,key=key,reference=base,**test,passed=all(test.values())))
    return table(tests,'paired_checks')
def slices():
    from analyze_i import metrics
    h,Y,sp,ref=load();p=h[sp];z=np.load(D/'timing.npz');y=Y[sp]
    rows=[]
    for tag,m in [('source',p.source),('year',p.year),('hemisphere',np.where(p.dec>=0,'north','south')),
                  ('fold',p.fold),('RA_sector',np.floor(p.ra/60)),('trigger_filter',p.first_band)]:
        for val in np.unique(m):
            use=np.asarray(m==val)
            for key in ['d1g5c0','d1g3c0','eig','prior','r111']:
                w=z[key][use];truth=y[use];n=sum(truth==2)
                rows.append(dict(subset=tag,level=val,arm=key,enrolled=sum(use),Ibc=n,TP=sum((truth==2)&(w[:,3]==2)),FP=sum((truth!=2)&(w[:,3]==2)),
                    scored=sum(w[:,3]>=0),AP=ap(truth[w[:,3]>=0]==2,w[w[:,3]>=0,2]) if sum((truth==2)&(w[:,3]>=0)) else np.nan))
    table(rows,'stability')
def finalize():
    lock();g=report();c=checks();slices()
    print('passed',sum(g.passed),sum(c.passed))
    assert not g.passed.any() and not c.passed.any()
    assert csv('admission').prior.all() and not np.load(D/'training.npz').files
    assert not csv('backfill').eligible.any()
    assert len(csv('frame'))==139 and len(csv('other_sources'))==61
    v=csv('visits')
    assert (v.spent<=6).all() and (v.elapsed<=90).all()
    assert csv('reasons').earlier_index.all()
    from eig_i import SINGLE
    selected=csv('single_admission');assert set(selected.id)==set(SINGLE['allNew'])
    assert not selected.V11_eligible.any() and not selected.paired.any() and not selected.prior.any()
    assert set(csv('roles').query("channel=='allNew'").extra)=={3}
    alt=[];joint=csv('timing_metrics').query("group=='sparse'").set_index('key')
    _,y,sparse,_=load();z=np.load(D/'timing.npz')
    for k in SINGLE:
        u=v[v.arm==k].set_index('oid');w=v[v.arm=='eig'].set_index('oid')
        changed=u.selected!=w.selected
        alt.append(dict(key=k,changes=changed.sum(),Ibc=sum(changed&(y[sparse]==2)),
            new=','.join(SINGLE[k]),classes_changed=sum(z[k][:,3]!=z['eig'][:,3]),ap_delta=joint.at[k,'AP']-joint.at['eig','AP']))
    print(table(alt,'single_effect').to_string(index=False))
    status=dict(status='V11 closed',deployed=False,qualification_cases_added=0,required_independent_Ibc=100,qualification_evaluated=False,
        paired_training_added=0,single_only_training=3,historical_sparse=1493,policies=v.arm.nunique(),gates_passed=int(g.passed.sum()),examined=len(g),paired_checks=len(c),
        paired_passed=int(c.passed.sum()),**csv('invariants').iloc[0].astype(int).to_dict())
    print(status)
    (D/'status.json').write_text(json.dumps(status,indent=2)+'\n')
if __name__=='__main__':finalize()
