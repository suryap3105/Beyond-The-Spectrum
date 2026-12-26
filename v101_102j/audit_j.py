"""Recheck schedules, intake, role separation, photometric identities and decision metrics."""
from stress_j import *
from sklearn.metrics import average_precision_score,f1_score
def main():
    lock();h,y,sp,ref,_,curves,cost=parent_data();p=h[sp];t=y[sp];pred=np.load(D/'pred.npz')
    assert len(h)==4577 and h.parent.is_unique and h.index.is_unique
    seen=[]
    for k in range(5):
        tr,ca,th,ix=roles(h,k);seen.extend(ix)
        assert all(not set(h.parent.iloc[g])&set(h.parent.iloc[ix]) for g in [tr,ca,th])
    assert sorted(seen)==list(range(len(h)))
    for name in ['training','requested','secondary','literature']:
        a=csv(name);assert not a.V11_eligible.any()
    x=csv('training');assert len(x)==1 and x.subtype.iloc[0]=='SN Ia' and not x.parent.isin(h.parent).any()
    a=csv('measurements');assert sum(~a.direct)==15 and sum(a.direct)==65
    assert (a.packet_proxy>=a.mjd-2/86400).all() and a.receipt.isna().all()
    visits=csv('visits');q=visits[visits.arm=='packet']
    assert not q.missing.any() and q.linked.sum()==49
    # Prefix-invariance test on every sparse parent at multiple observation boundaries.
    checked=0;log=csv('stress_visits');groups={k:g.set_index('oid') for k,g in log.groupby('tag')}
    for i,o in enumerate(p.index):
        a,l=curves[o];sec=cost[o]
        for method in ['mono','pair']:
            for name,delay in [('now',0),('day1',1),('day3',3)]:
                seq=np.fromstring(groups[name+'_'+method].at[o,'selected'],sep=' ',dtype=int)
                assert len(seq)<=7 and np.all(np.diff(seq)>0)
                n=min(len(a),2+(i+delay)%max(1,len(a)-1))
                early=choose(a[:n],sec[:n],method,delay)
                assert np.array_equal(seq[seq<n],early)
                checked+=1
    q=csv('colors');r=q[q.dc.notna()]
    assert r.gap.between(3,30).all() and (r.exact==(r.gap<=5)).all()
    np.testing.assert_allclose(r.dc,(r.c1-r.c0)/r.gap,atol=1.e-10)
    np.testing.assert_allclose(r.err_dc,np.hypot(r.e0,r.e1)/r.gap)
    np.testing.assert_allclose(r['diff'],r.dg-r.dr,atol=1.e-10)
    for _,u in csv('matched').groupby(['group','tag']):
        ids=u[['Ibc','Ia','II']].to_numpy().ravel()
        assert len(set(ids))==len(ids)
    ctrl=np.load(I/'timing.npz');assert np.array_equal(pred['ids'],ctrl['ids'])
    for key in ['H','day1','day3','direct']:
        np.testing.assert_allclose(pred[key+'__base'],ctrl[MAIN if key=='H' else key+'_'+MAIN],equal_nan=True,atol=1.e-8)
    score=csv('metrics');assert len(score)==2*(len(pred.files)-1)
    for m in score.itertuples():
        u=ref.copy();u[sp]=pred[m.key];use=sp if m.group=='sparse' else np.ones(len(y),bool)
        supported=use&(u[:,3]>=0);truth=y==2;alert=u[:,3]==2
        tp=sum(use&truth&alert);fp=sum(use&~truth&alert)
        assert m.TP==tp and m.FP==fp and m.supported==sum(supported)
        assert np.isclose(m.AP,average_precision_score(truth[supported],u[supported,2]))
        assert np.isclose(m.macro_F1,f1_score(y[use],u[use,3],labels=[0,1,2],average='macro'))
        assert np.isclose(m.low,low(truth[supported],u[supported,2]))
        assert np.isclose(m.recall,tp/sum(use&truth)) and np.isclose(m.FPR,fp/sum(use&~truth))
        assert np.isclose(m.precision_083,.083*m.recall/(.083*m.recall+.917*m.FPR))
    assert not score.passes.any() and not csv('selection').pass_all.any()
    assert not csv('frontier').joint.any() and not csv('rate_likelihood')[['passes','combined_pass']].any().any()
    # Count unsupported as below every scored parent for sensitivity only.
    sensitivity=[]
    for k in pred.files[1:]:
        u=pred[k];sensitivity.append(dict(key=k,AP_all=average_precision_score(t==2,np.nan_to_num(u[:,2],nan=-1.))))
    table(sensitivity,'support_sensitivity')
    rows=[]
    for k in ['H__base','H__A','H__B','mono__B','pair__B','pair__initial','pair__rates']:
        v=pred[k];base=pred['H__base']
        for c in np.unique(p.subtype[t==2]):
            ix=(p.subtype==c).to_numpy()
            rows.append(dict(key=k,subtype=c,n=sum(ix),scored=sum(ix&(v[:,3]>=0)),recovered=sum(ix&(v[:,3]==2)),gained=sum(ix&(v[:,3]==2)&(base[:,3]!=2)),lost=sum(ix&(v[:,3]!=2)&(base[:,3]==2))))
    table(rows,'subtype')
    b=csv('cost');n=int(b[(b.arm=='H')&(b['pop']=='fixed')].n.iloc[0]);assert n==1088
    state=dict(status='V11 closed',deployed=False,qualification_evaluated=False,qualification_cases_added=0,
        new_training_controls=1,new_ordinary_Ib_Ic=0,new_II=0,forced_recovered=15,actual_packet_receipts_known=False,
        sparse=len(t),Ibc=sum(t==2),combined=len(h),prefix_checks=checked,main_evaluations=len(score),gate_passes=int(sum(score.passes)),
        rate_diagnostics=len(csv('rate_likelihood')),fusion_enabled=False,primary_advances=0,fp_max_at_50=32,matched_exposure=n)
    (D/'status.json').write_text(json.dumps(state,indent=2,default=int)+'\n')
    print(state)
if __name__=='__main__':main()
