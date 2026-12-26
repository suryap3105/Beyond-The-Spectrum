"""Historical refit comparisons with immutable parent tests and unchanged promotion rules."""
from refit_c import *
from assess_a import detail
def collect(keys,n):
    pred={};seen=np.zeros(n,int)
    for k in keys:
        a=U.read(D/f'f{k:02}.npz')
        j=a['corrected_test'];seen[j]+=1
        for key,v in a.items():
            if '__' in key and not key.endswith(('_raw','_params')):
                pred.setdefault(key,np.full((n,4),np.nan))[j]=v
    if min(keys)==0:
        assert (seen[:N]==1).all() and np.array_equal(seen[N:],M.h.role.eq('test'))
    elif len(keys)>1:assert (seen==1).all()
    assert seen.max()==1
    return pred,seen==1
def frontier(y,v):
    j=np.argsort(-v[:,2],kind='stable')
    end=np.flatnonzero(np.r_[np.diff(v[j,2])!=0,True])
    tp=np.cumsum(y[j]==2)[end];fp=np.cumsum(y[j]!=2)[end]
    need=int(np.ceil(sum(y==2)*.6));cap=int(sum(y!=2)*.04)
    return dict(required=need,cap=cap,fp_for_60=int(fp[tp>=need][0]),tp_at_cap=int(max([0]+list(tp[fp<=cap]))))
def select(scores,transfer,paired):
    rows=[]
    for pol in POLS:
        ref=pol+'__baseline';key=pol+'__corrected'
        ok=dict(full_support=True,absolute=True,gains=True,noninferior=True)
        for group in ['sparse','combined']:
            m=scores.loc[(group,key)]
            z=paired[(paired.group==group)&(paired.reference==ref)&(paired.key==key)].set_index('metric')
            ok['full_support']&=m.coverage==1
            ok['absolute']&=m.passes
            ok['gains']&=all(z.loc[f,'delta']>=.01 and z.loc[f,'lower']>0 for f in ['AP','recall'])
            ok['noninferior']&=all(z.loc[f,'lower']>=-.01 for f in ['AP','low']) and z.loc['ECE','upper']<=.01 and all(z.loc[f,'upper']<=.025 for f in ['loss','balanced'])
        ok['source']=all(scores.loc[(a,key),f]>scores.loc[(a,ref),f] for a in ['sparse_main','sparse_added'] for f in ['AP','recall'])
        ok['transfer']=all(transfer.loc[(a,'sparse',key),f]>transfer.loc[(a,'sparse',ref),f] for a in ['time','fields','sky'] for f in ['AP','recall'])
        rows.append(dict(key=key,**ok,advance=all(ok.values())))
    pd.DataFrame(rows).to_csv(R/'selection.csv',index=False)
def assess():
    M.init();y=K.y;g=K.group_masks()
    allp,j=collect(range(5),N+len(M.h));p={k:v[:N] for k,v in allp.items()}
    old=U.read(OLD/'heldout.npz');joint=U.read(OLD/'joint.npz')
    for pol in POLS:
        for key in ['baseline','complete']:
            t=pol+'__'+key;np.testing.assert_array_equal(p[t],old[t])
        for k,l in [('baseline','joint_base'),('complete','joint_B'),('fixed','fixed')]:
            p[pol+'__'+l]=joint[pol+'__'+k]
    U.write(R/'heldout.npz',ids=K.ids[:N],**p)
    t=j[N:];a={k:v[N:][t] for k,v in allp.items()}
    U.write(R/'tests.npz',ids=M.h.index[t].to_numpy(str),**a)
    metrics=[];gates=[];transfer=[];paired=[];stress=[];tests=[]
    for late in [False,True]:
        z=M.h.delayed.to_numpy()[t]==late
        for key,v in a.items():tests.append(dict(delayed=late,key=key,**U.metric(W.y[N:][t][z],v[z])))
    for group in ['sparse','combined','sparse_main','sparse_added']:
        mask=g[group]
        for key,v in p.items():
            assert np.isfinite(v).all()
            m=detail(y[mask],v[mask])
            metrics.append(dict(group=group,key=key,**m,**frontier(y[mask],v[mask])))
            for k,val in U.evaluate(m).items():gates.append(dict(group=group,key=key,metric=k,value=m[k],passed=val))
    for k in range(5,30):
        a=U.read(D/f'f{k:02}.npz');ix=a['corrected_test']
        for group in ['sparse','combined']:
            m=g[group][ix]
            for pol in POLS:
                d={tag:U.metric(y[ix][m],a[pol+'__'+tag][m]) for tag in ['baseline','complete','corrected']}
                for tag in ['baseline','complete']:
                    stress.append(dict(rep=k,group=group,ref=tag,policy=pol,**{f:d['corrected'][f]-d[tag][f] for f in ['recall','AP','low','FPR','loss','balanced','ECE']}))
    for k,name in [(30,'time'),(31,'field0'),(32,'fields'),(37,'sky')]:
        v,ok=collect([k] if k<32 else range(k,k+5),U.MAIN if k==32 else N)
        for group in ['sparse','combined']:
            mask=ok&g[group][:len(ok)]
            for key,a in v.items():transfer.append(dict(test=name,group=group,key=key,**U.metric(y[:len(ok)][mask],a[mask])))
    for f,v in [('metrics',metrics),('gates',gates),('transfer',transfer),('refits',stress),('independent_test',tests)]:
        pd.DataFrame(v).to_csv(R/(f+'.csv'),index=False)
    print(pd.DataFrame(metrics).query("group=='sparse'")[['key','TP','FP','AP','low','gates','fp_for_60','tp_at_cap']].round(4).to_string(index=False),flush=True)
    for group in ['sparse','combined']:
        for pol in POLS:
            for tags in [('baseline','corrected','joint'),('complete','training','cutoff','corrected'),('joint_B','joint'),('fixed','joint')]:
                paired.extend(U.H.draws(y,p,g[group],group,[pol+'__'+v for v in tags],False))
    paired=pd.DataFrame(paired);paired.to_csv(R/'paired.csv',index=False)
    select(pd.DataFrame(metrics).set_index(['group','key']),pd.DataFrame(transfer).set_index(['test','group','key']),paired)
if __name__=='__main__':assess()
