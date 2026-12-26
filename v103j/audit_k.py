"""Independent accounting and regression checks for all main predictions."""
from train_k import *
from sklearn.metrics import f1_score
def main():
    h,y,sp,ref,z,ix=setup();t=y[sp];p=h[sp];ident=p.index.to_numpy(str);allids=h.index
    assert len(set(h.parent))==len(h)==4577 and len(p)==1493 and sum(t==2)==83
    old=np.load(J/'pred.npz');data=csv('features');bags=csv('bag_members')
    for arm in ['H','degrade','weather','missing']:
        a=data[data.arm==arm]
        assert np.array_equal(a.oid,h.index) and a.n.between(1,7).all()
    assert not data.duplicated(['oid','arm']).any()
    trk=csv('fit_counts');reg=csv('channels');checks=0;seen=[]
    w=data[data.arm=='H'].set_index('oid').loc[h.index]
    for k in range(5):
        tr,ca,th,te=roles(h,k);seen.extend(te)
        assert set(bags.loc[bags.fold==k,'oid'])<=set(h.index[tr])
        for sub,group in bags[bags.fold==k].groupby(['group','rep']):
            assert group.oid.is_unique and len(group)==sum(w.rate_strong.iloc[tr])
            if sub[0]=='signal_mix':
                assert np.array_equal(np.bincount(y[tr][w.rate_strong.iloc[tr].to_numpy()]),np.bincount(y[h.index.get_indexer(group.oid)]))
            checks+=1
        for tag,cols in [('compact',SOFT),('B_pruned',PHASE)]:
            for c in [0,1]:
                use=tr[y[tr]!=1-c];X=w[cols.split()].astype(float).reset_index(drop=True)
                X.loc[np.r_[te,ca,th],:]=-123456.
                kept,_=pick(X,use,y,True)
                v=reg[(reg.fold==k)&(reg.other==c)&(reg['mode']==tag)]
                assert ' '.join(kept)==v.kept.iloc[0]
                checks+=1
    assert sorted(seen)==list(range(len(h)))
    ids=pd.read_csv(R/'v10/inputs/identity_records.csv.gz',usecols=['object_id','aliases']).fillna('')
    names='\n'.join(ids.object_id+'|'+ids.aliases).lower()
    ps=csv('ps1');assert ps.prior.all() and not ps.ready.any()
    assert all(o.lower() in names for o in ps.oid)
    host=csv('hosts').set_index('oid').loc[h.index];assert not host.live.any() and (host.loc[host.available,'release_bound']<h.trigger[host.available]).all()
    assert not (host.available&host.conflict).any()
    assert csv('physical').bf.max()<=0.
    scores=csv('metrics');front=csv('frontier').set_index('key')
    packs={}
    for fn,tag in [('pred',''),('base_pred','H__core_'),('physical_pred','H__physics_')]:
        u=np.load(D/(fn+'.npz'));assert np.array_equal(u['ids'],ident)
        for key in u.files[1:]:
            packs[tag+key]=u[key]
    assert len(packs)*2==len(scores)==560
    for arm in ARMS:
        np.testing.assert_allclose(packs[arm+'__B'],old[arm+'__B'],equal_nan=True,atol=1e-8)
        for name,mask in [('gate_measured','rate_any'),('gate_signal','rate_strong'),('gate_precise','rate_ok')]:
            missing=~data[data.arm==arm].set_index('oid').loc[p.index,mask].to_numpy()
            np.testing.assert_allclose(packs[arm+'__'+name][missing],old[arm+'__base'][missing],atol=1.e-9,equal_nan=True)
    np.testing.assert_allclose(packs['H__core_original'],old['H__base'],equal_nan=True,atol=1.e-8)
    assert not csv('selection').advance.any() and not csv('gates').passed.any()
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
    for name in ['bags','seed_pred','size_pred','guard_pred','weight_pred']:
        z0=np.load(D/(name+'.npz'));assert np.array_equal(z0['ids'],ident)
        for k in z0.files[1:]:
            assert np.array_equal(z0[k][:,3]>=0,old['H__base'][:,3]>=0)
    wt=csv('weighting')
    assert not wt.passes.any() and not wt.joint.any()
    for filename,archive,column in [('bags','bags','name'),('weighting','weight_pred','variant'),('size_controls','size_pred','variant'),('guard','guard_pred','guard')]:
        pack=np.load(D/(archive+'.npz'))
        for rr in csv(filename).to_dict('records'):
            v=pack[rr[column]];obs=metrics(t,v)
            assert np.isnan(rr['precision_083'])==(rr['TP']+rr['FP']==0)
            fields=['TP','FP','AP','precision_083','low']
            np.testing.assert_allclose([obs[k] for k in fields],[rr[k] for k in fields],atol=1e-10,equal_nan=True,err_msg=filename+' '+rr[column])
    b=csv('bags')
    assert not b.passes.any() and not b.combined_pass.any() and not front.joint.any()
    queue=csv('queues')
    for mode,q in queue.groupby('variant'):
        assert q.oid.is_unique and len(q)==21 and sum(q.Ibc)==front.at['H__'+mode,'queueTP']
    w0=data[data.arm=='H'].set_index('oid')
    changes=[];v=old['H__base']
    for name in ['compact','B_pruned','only_measured','only_signal','core_only_measured','core_only_signal']:
        g=packs['H__'+name]
        for r in np.flatnonzero((v[:,3]==2)!=(g[:,3]==2)):
            o=ident[r]
            changes.append(dict(name=name,oid=o,parent=p.at[o,'parent'],subtype=p.at[o,'subtype'],old=v[r,3],new=g[r,3],old_prob=v[r,2],new_prob=g[r,2],paired_rate=w0.at[o,'rate_any'],joint_rate=np.isfinite(w0.at[o,'j_rate'])))
    table(changes,'decisions')
    effect=csv('effects');r=effect[(effect.key=='H__compact')&(effect.base=='H__control')&(effect.endpoint=='AP95')].iloc[0]
    assert np.isclose(r.delta,scores[(scores.key=='H__compact')&(scores.population=='sparse')].AP.iloc[0]-metrics(t,v)['AP'])
    state=dict(study='V10.3J',status='V11 closed',qualification_evaluated=False,qualification_cases_added=0,live_host_receipts=0,PS1_new=0,main_evaluations=len(scores),configurations=len(packs),rotations=5,training_checks=checks,scored_sparse=sum(v[:,3]>=0),sparse=len(p),sparse_Ibc=sum(t==2),core_replication=True,policy_changed=False,gate_passes=0,advances=0,deployed=False)
    (D/'status.json').write_text(json.dumps(state,indent=2,default=int)+'\n')
    print(state)
if __name__=='__main__':main()
