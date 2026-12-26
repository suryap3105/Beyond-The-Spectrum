"""Independent consistency checks on identities, roles, saved models, policies and reported results."""
from apply_k import *
from report_k import assemble,fixed_fpr,precision,bounds
import overlap_k
from sklearn.metrics import average_precision_score
def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-9,rtol=0,equal_nan=True)
def table(key):return pd.read_csv(R/(key+'.csv'))
def replay(k,a,b):
    pos=a['pos']
    for name in VIEW:
        def verify(prefix,data,want):
            model=joblib.load(M/f'{prefix}_{name}_{k}.joblib')
            close(infer(name,model,data),want)
        x=K.features[name][pos]
        verify('pool',x,a[name])
        if name in MAIN_V:
            for i in (0,1):
                g=K.binary[pos]==i
                verify('split'+str(i),x[g],b[name][g])
    z=np.column_stack([K.features['gr_peak'],K.binary,K.cell==0,K.cell==1,K.cell==2,
                     np.log1p(K.ledger.nights),np.log1p(K.ledger.n_pairs),K.ledger.span]).astype('f4')
    close(infer('explicit',joblib.load(M/f'explicit_{k}.joblib'),z[pos]),b['explicit'])
def verify_fold(k):
    s=K.roles(k);a=load(k,'pool');b=load(k,'split')
    ix=s['test'];ctrl=np.arange(N,len(K.ids)) if k<5 else np.array([],int)
    dest=np.r_[ix,ctrl];pos=np.unique(np.r_[s['cal2'],s['cut2'],dest])
    assert not np.intersect1d(pos,s['train']).size
    for scores in (a,b):
        assert scores['stamp'].item()==B.sha(R/'design_seal.json')
        for field,val in dict(pos=pos,**s).items():assert np.array_equal(scores[field],val)
    if k<5:replay(k,a,b)
    count=0
    for stage in ['fixed','special']:
        with np.load(F/f'{stage}{k:02}.npz') as data:rec=dict(data)
        assert rec['stamp'].item()==B.sha(R/'policy_seal.json')
        assert np.array_equal(rec['ix'],ix) and np.array_equal(rec['ctrl'],ctrl)
        cases=list(plans(k,stage))
        assert rec['keys'].tolist()==[tag(*case) for case in cases]
        assert rec['outputs'].shape==(len(cases),len(dest),4)
        for j,(name,kind,mode,extra,guard) in enumerate(cases):
            raw=b['explicit'] if kind=='explicit' else route(a[name],b.get(name),kind)
            coef=rec['coefficients'][j];cut=rec['cuts'][j]
            ic=s['cal2' if extra else 'cal'];it=s['cut2' if extra else 'cut']
            if k<5 and not guard:
                close(coef,calibrator(raw[np.searchsorted(pos,ic)],K.y[ic],K.cell[ic],K.binary[ic],mode))
            p=transform(raw,K.cell[pos],K.binary[pos],mode,coef)
            assert np.isfinite(p).all() and p.min()>=0
            close(p.sum(1),1.)
            g=K.cell[it];z=p[np.searchsorted(pos,it),2]
            expected,_=cuts(it,K.y[it],z,g,guard)
            assert np.array_equal(cut,expected) and feasible(K.y[it],z>=cut[g])
            actual=rec['outputs'][j]
            close(actual,act(p[np.searchsorted(pos,dest)],K.cell[dest],cut))
            if k<5 and kind=='pool' and mode=='legacy' and not extra and not guard and name!='model_peak':
                with np.load(D/'rotations'/f'rot{k:02}.npz') as old:
                    close(actual[:len(ix)],old[name])
            count+=1
    return count
def run():
    if not __debug__:raise RuntimeError('Use Python without -O')
    for name in ['design','pool','split','policy','fixed','special']:C.verify(R/(name+'_seal.json'))
    K.init()
    assert len(set(K.ids))==N+794 and K.h.parent.is_unique
    assert (~K.q).sum()==1493 and sum((~K.q)&(K.y==2))==83 and sum(K.y==2)==213
    assert table('coverage').object_id.tolist()==list(K.ids)
    assert table('coverage').cell.tolist()==list(np.array(CELLS)[K.cell])
    n=sum(verify_fold(k) for k in range(42))
    print('Verified all 42 partitions, 75 model bundles and',n,'sets of forecasts and cutoffs',flush=True)
    pred,other=assemble(range(5),['fixed','special'])
    assert len(pred)==146 and all(a.shape==(5,794,4) for a in other.values())
    m=table('metrics').set_index(['group','key'])
    gates=table('gates').set_index(['group','key','metric'])
    assert len(gates)==146*2*len(GATES) and gates.index.is_unique
    with np.load(R/'heldout.npz') as data:
        assert np.array_equal(data['ids'],K.ids[:N]) and set(data.files)==set(pred)|{'ids'}
        for name,v in pred.items():close(v,data[name])
    for group in ['sparse','combined']:
        mask=K.group_masks()[group];t=K.y[mask]
        for key,v in pred.items():
            x=v[mask];z=metric(t,x)
            assert z['coverage']==1 and sum((x[:,3]==2)&(t==2))==z['TP']
            close(average_precision_score(t==2,x[:,2]),z['AP'])
            row=m.loc[(group,key),:]
            for field,num in {**z,**precision(z),**fixed_fpr(t,x),**bounds(t,x)}.items():
                close(float(row[field]),float(num))
            for f,ok in evaluate(z).items():
                g=gates.loc[(group,key,f),:]
                assert g.passed==ok and g.threshold==GATES[f][0]
                close(g.value,z[f])
    selection=table('selection')
    assert len(selection)==138 and not selection.advance.any() and not m.loc[['combined','sparse']].passes.any()
    assert len(table('inner_draws'))==12000 and len(table('effects'))==105
    assert table('refits').query("group=='sparse'").groupby('key').rep.nunique().eq(25).all()
    for scenario in ['stress','day30']:
        with np.load(R/(scenario+'_input.npz')) as x,np.load(R/(scenario+'_calls.npz')) as b:
            ok=x['ok'];assert len(b.files)==15 and np.all(x['group'][~ok]==-1)
            for name in b.files:
                v=b[name]
                assert np.array_equal(v[:,3]>=0,ok) and np.isnan(v[~ok,:3]).all() and np.all(v[~ok,3]==-1)
                close(v[ok,:3].sum(1),1.)
    with np.load(R/'sensitivity.npz') as b:
        for name in MAIN_V:
            close(b[name+'_base'],pred[tag(name)])
            for mode in ['ibc_only','limited']:
                close(b[name+'_'+mode][:,3],pred[tag(name)][:,3])
                close(b[name+'_'+mode][:,:3].sum(1),1.)
    overlap_k.run(False)
    m=table('threshold_followup').set_index(['group','key'])
    with np.load(R/'threshold_followup.npz') as b:
        assert len(b.files)==48 and not m.loc[['combined','sparse']].passes.any()
        for key in b.files:
            ref,opt=key.rsplit('__',1)
            v=b[key]
            close(v[:,:3],pred[ref][:,:3])
            if opt=='00':close(v,pred[ref])
            if opt[-1]=='1':assert np.all((v[:,3]!=2)|(b[key[:-1]+'0'][:,3]==2))
            for group in ['combined','sparse']:
                j=K.group_masks()[group]
                z=metric(K.y[j],v[j])
                for field in ['TP','FP','recall','precision_083','FPR','gates']:
                    close(z[field],m.loc[(group,key),field])
    print('Verified 48 additional operating rule comparisons')
    print('Verified 146 complete policies, sparse and combined metrics, 2336 gate checks, stress abstention and sensitivity decisions')
if __name__=='__main__':run()
