"""Rebuild decisions, validate role isolation, recompute core metrics without study scoring code."""
from policy_l import *
from sklearn.metrics import f1_score
def main():
    h,y,sp,ref,z,ix,d=hostfree();t=y[sp];p=h[sp];ident=p.index.to_numpy(str)
    assert len(set(h.parent))==len(h)==4577 and len(p)==1493 and sum(t==2)==83
    seen=[];checks=0;prior=np.load(K/'pred.npz');Q=np.load(D/'pred.npz');sets0=np.load(D/'sets.npz')
    packs={key:Q[key] for key in Q.files[1:]}
    assert np.array_equal(ident,Q['ids']) and np.array_equal(ident,sets0['ids'])
    front=csv('frontier').set_index('key');scores=csv('metrics');coef0=csv('coefficients')
    sel=csv('selection');gates=csv('gates');decisions=csv('guard')
    counts=csv('features');fit=csv('reliability')
    assert len(packs)==97 and len(scores)==194 and len(csv('factorial'))==310
    assert (fit[fit.selection==1].weight>=0).all()
    for r in fit[fit.selection==1].itertuples():
        assert (r.weight>0)==(min(r.native,r.noise,r.missing,r.weather)>.5 and r.min_support>=5)
    for x in itertools.product('01',repeat=5):assert 'H__'+''.join(x) in packs
    for arm in ARMS:
        a=packs[arm+'__control'];b=packs[arm+'__compact']
        np.testing.assert_allclose(a,prior[arm+'__control'],equal_nan=True)
        np.testing.assert_allclose(b,prior[arm+'__compact'],equal_nan=True)
        assert np.array_equal(a[:,3]>=0,ix[arm]>=0)
        if not decisions.allow.any():np.testing.assert_array_equal(a,packs[arm+'__guard'])
    for k in range(5):
        tr,ca,th,te=roles(h,k);seen.extend(te)
        assert len(set(np.concatenate([tr,ca,th,te])))==sum(map(len,[tr,ca,th,te]))
        for seed in [407,913]:
            A=np.load(D/f'e{seed}_{k}.npz');C=A['confidence'];E=A['evidence'];W=A['alpha']
            assert np.array_equal(A['training'],h.index[tr]) and np.array_equal(ident,A['ids'])
            assert np.isfinite(E).all() and np.isfinite(C).all() and np.isfinite(W).all()
            assert C.min()>=0 and C.max()<=1 and W.min()>=0 and np.max(abs(E))<=3
            for j,arm in enumerate(A['arms']):
                u=d[arm].loc[p.index];pos=slice(j*len(p),(j+1)*len(p))
                for g,(anchor,names,err) in enumerate(channels.values()):
                    absent=u[anchor].isna().to_numpy()
                    assert not np.any(E[:,pos,:,g][:,absent]) and not np.any(C[:,pos,:,g][:,absent])
                    checks+=1
            # Change every label outside the calibration partition and verify identical coefficients.
            b=coef0[(coef0.seed==seed)&(coef0.fold==k)&(coef0.tag=='11')].iloc[0][heads].to_numpy(float)
            prob=z['p'+str(k)][np.maximum(ix['H'],0)]
            test=p.index.isin(h.index[te])&(ix['H']>=0);cal=p.index.isin(h.index[ca])&(ix['H']>=0)
            s=aggregate(E,C,W,1,1)[:len(p)];shuffled=t.copy();shuffled[~cal]=(shuffled[~cal]+1)%3
            np.testing.assert_allclose(coef(prob,s,shuffled,cal),b,atol=1.e-8)
            pred=correction(prob,s,b,PRIMARY)
            tag=PRIMARY if seed==407 else 'seed913'
            np.testing.assert_allclose(packs['H__'+tag][test],decide(pred[test],z['cut'+str(k)]))
            np.testing.assert_array_equal(correction(prob,np.zeros_like(s),b,PRIMARY),prob)
            if seed==407:
                q=p.index.isin(h.index[th])&(ix['H']>=0)
                masked=t.copy();masked[~q]=(masked[~q]+1)%3
                for name,w in [('control',prob),(PRIMARY,pred)]:
                    reg,_=sets(masked,w,q,test)
                    assert np.array_equal(reg[test],sets0[name][test])
                vals=decisions[decisions.fold==k].set_index('model')
                assert allow(vals.loc['control'],vals.loc[PRIMARY])==bool(vals.allow.iloc[0])
                assert np.all(sets0[PRIMARY][test,2]) and sum(q&(t==2))<9
    assert sorted(seen)==list(range(len(h))) and checks==350 and len(counts)==1260
    assert not sel.advance.any() and not gates.passed.any() and not front.joint.any()
    for r in scores.itertuples():
        v=ref.copy();v[sp]=packs[r.key];mask=sp if r.population=='sparse' else np.ones(len(h),bool)
        use=mask&(v[:,3]>=0);t0=y==2;yes=v[:,3]==2
        assert sum(use)==r.supported and sum(yes&mask&t0)==r.TP and sum(yes&mask&~t0)==r.FP
        assert np.isclose(average_precision_score(t0[use],v[use,2]),r.AP)
        assert np.isclose(f1_score(y[mask],v[mask,3],labels=[0,1,2],average='macro'),r.macro_F1)
        assert np.isclose(r.low,low(t0[use],v[use,2]))
        assert np.isclose(r.recall,r.TP/sum(mask&t0)) and np.isclose(r.FPR,r.FP/sum(mask&~t0))
        assert np.isclose(r.precision_083,.083*r.recall/(.083*r.recall+.917*r.FPR))
        if r.population=='sparse':
            w=v[sp];ok=w[:,3]>=0
            cut=np.sort(w[ok&(t==2),2])[-50]
            assert sum((t!=2)&(w[:,2]>=cut))==front.at[r.key,'needed']
            assert cap(t,w[:,2],32)==front.at[r.key,'tp32']
            assert cap(t,w[:,2],56)==front.at[r.key,'tp56']
    assert .083*50/83/(.083*50/83+.917*32/1410)>=.7>.083*50/83/(.083*50/83+.917*33/1410)
    for (mode,policy),q in csv('queues').groupby(['variant','policy']):
        assert q.oid.is_unique and len(q)==21 and sum(q.Ibc)==front.at['H__'+mode,'queueTP' if policy=='fixed' else 'proportional']
    for (mode,excluded,method),u in csv('referrals').groupby(['model','excluded','method']):
        base='control' if excluded=='after_control' else str(mode)
        assert len(u)==21 and u.oid.is_unique
        assert np.all(packs['H__'+base][p.index.get_indexer(u.oid),3]!=2)
    assert sum(sets0[PRIMARY].sum(1)==1)==0
    assert not decisions.allow.any() and not csv('stability').margins_pass.any()
    assert all(not set(r.split())-set(' '.join(v[1] for v in channels.values()).split()) for r in counts['columns'].dropna())
    state=dict(study='V10.4J',status='V11 closed',qualification_evaluated=False,qualification_cases_added=0,main_evaluations=len(scores),configurations=len(packs),
               factorial_cells=32,rotations=5,outer_seeds=2,missingness_checks=checks,inner_feature_records=len(counts),scored_sparse=sum(ix['H']>=0),
               sparse=len(p),sparse_Ibc=sum(t==2),core_replication=True,policy_changed=False,overrides=int(decisions.allow.sum()/2),
               gate_passes=gates.passed.sum(),advances=sel.advance.sum(),deployed=False)
    (D/'status.json').write_text(json.dumps(state,indent=2,default=int)+'\n')
    print(state)
if __name__=='__main__':main()
