"""Held-out performance on common identities, supplemental test sets and acquisition contrasts."""
import fit_b as M
from fit_b import *
from assess_a import detail
def loadfit(k):
    f=U.read(D/f'f{k:02}.npz')
    return f,dict(zip(f['keys'],f['values']))
def collect(first,n):
    seen=np.zeros(n,int);pred={}
    for k in range(first,first+5):
        f,models=loadfit(k);j=f['baseline_test']
        seen[j]+=1
        for name,v in models.items():pred.setdefault(name,np.full((n,4),np.nan))[j]=v
    if first==0:
        assert np.all(seen[:N]==1) and np.array_equal(seen[N:]==1,M.h.role.eq('test'))
        assert seen.max()==1
    else:assert (seen==1).all()
    return pred
def report():
    M.init()
    ref=U.read(AR/'heldout.npz')
    allp=collect(0,N+len(M.h))
    p={k:v[:N] for k,v in allp.items()}
    fresh=U.read(R/'frozen_new.npz')
    assert np.array_equal(fresh.pop('ids'),M.h.index)
    fresh.pop('assignment')
    # Compare the new quality arm and revised measurement cut separately from classifier changes.
    q=U.read(R/'schedule_calls.npz');sp=~K.q
    assert np.array_equal(q['ids'],K.ids[:N][sp])
    for pol in POLS:
        key=pol+'__baseline'
        np.testing.assert_allclose(p[key],ref[key],atol=1.e-9,rtol=0)
        jt=M.h.role.eq('test').values
        np.testing.assert_allclose(allp[key][N:][jt],fresh[pol+'__full'][jt],rtol=0,atol=1.e-9)
        p[pol+'__full']=ref[pol+'__fixed_full']
        a=p[pol+'__full'].copy();a[sp]=q[pol+'__drb'];p[pol+'__drb']=a
    U.write(R/'heldout.npz',ids=K.ids[:N],**p)
    U.write(R/'independent_test.npz',ids=fresh_ids(),**{name:a[N:][jt] for name,a in allp.items()})
    y=K.y;h=M.h;t=W.y[N:];metrics=[];gates=[];changes=[];paired=[];new=[]
    for label,j in [('primary',~h.delayed),('delayed',h.delayed),('all',h.role.notna()),('primary_repeat',~h.delayed&h.full_repeat),('all_repeat',h.full_repeat),
                  ('primary_test',~h.delayed&h.role.eq('test')),('all_test',h.role.eq('test'))]:
        j=j.to_numpy()
        for key,v in fresh.items():new.append(dict(group=label,model='frozen',key=key,**U.metric(t[j],v[j])))
        if label.endswith('_test'):
            for key,v in allp.items():new.append(dict(group=label,model='refit',key=key,**U.metric(t[j],v[N:][j])))
    for group,j in K.group_masks().items():
        if len(np.unique(y[j]))!=3:continue
        for key,v in p.items():
            refname=key.split('__')[0]+'__baseline';m=detail(y[j],v[j])
            a=p[refname][:,3]==2;b=v[:,3]==2;pos=y==2
            metrics.append(dict(group=group,key=key,**m))
            changes.append(dict(group=group,key=key,gained=sum(j&pos&~a&b),lost=sum(j&pos&a&~b),added_false=sum(j&~pos&~a&b),removed_false=sum(j&~pos&a&~b)))
            if group in ['combined','sparse']:
                for metric,passed in U.evaluate(m).items():gates.append(dict(group=group,key=key,metric=metric,value=m[metric],passed=passed))
        if group in ['combined','sparse']:
            for pol in POLS:
                stem=pol+'__'
                for arms in [[a for a in p if a.startswith(stem)],[stem+'det',stem+'trained'],[stem+'trained',stem+'complete'],[stem+'initial',stem+'complete'],[stem+'full',stem+'drb']]:
                    paired+=U.H.draws(y,p,j,group,arms,False)
    for name,rows in [('metrics',metrics),('gates',gates),('changes',changes),('paired',paired),('transfer_new',new)]:pd.DataFrame(rows).to_csv(R/(name+'.csv'),index=False)
    print(pd.DataFrame(metrics).query("group=='sparse'")[['key','TP','FP','AP','low','loss','balanced','gates']].round(4).to_string(index=False))
def fresh_ids():return M.h.index[M.h.role.eq('test')].to_numpy(str)
def repeat():
    M.init()
    y=K.y;g=K.group_masks();checks=[];rows=[];select=[]
    for k in range(5,30):
        b,p=loadfit(k);j=b['ix']
        for name in ['sparse','combined']:
            ok=g[name][j];t=y[j][ok]
            a={key:U.metric(t,v[ok]) for key,v in p.items()}
            for key,m in a.items():
                ref=key.split('__')[0]+'__baseline'
                if key!=ref:checks.append(dict(rep=k,group=name,key=key,**{f:m[f]-a[ref][f] for f in ['AP','low','recall','loss','FPR','balanced','ECE']}))
    for k,test in [(30,'time'),(31,'field0'),(32,'fields'),(37,'sky')]:
        if k<=31:
            f,p=loadfit(k);idx=f['ix']
        else:
            n=U.MAIN if k==32 else N
            p=collect(k,n);idx=np.arange(n)
        for group in ['sparse','combined']:
            m=g[group][idx]
            for key,v in p.items():rows.append(dict(test=test,group=group,key=key,**U.metric(y[idx][m],v[m])))
    pd.DataFrame(rows).to_csv(R/'transfer.csv',index=False);pd.DataFrame(checks).to_csv(R/'refits.csv',index=False)
    tf=pd.DataFrame(rows).set_index(['test','group','key']);scores=pd.read_csv(R/'metrics.csv').set_index(['group','key'])
    frame=pd.read_csv(R/'paired.csv')
    for pol in POLS:
        ref=pol+'__baseline'
        for arm in list(SPEC)[1:]:
            key=pol+'__'+arm
            ok=dict(full_support=True,absolute=True,gains=True,noninferior=True)
            for group in ['sparse','combined']:
                target=scores.loc[(group,key)]
                z=frame[(frame.group==group)&(frame.reference==ref)&(frame.key==key)].set_index('metric')
                ok['full_support']&=target.coverage==1
                ok['absolute']&=target.passes
                ok['gains']&=all(z.loc[f,'delta']>=.01 and z.loc[f,'lower']>0 for f in ['AP','recall'])
                ok['noninferior']&=all(z.loc[f,'lower']>=-.01 for f in ['AP','low']) and z.loc['ECE','upper']<=.01 and all(z.loc[f,'upper']<=.025 for f in ['loss','balanced'])
            ok['source']=all(scores.loc[(a,key),f]>scores.loc[(a,ref),f] for a in ['sparse_main','sparse_added'] for f in ['AP','recall'])
            ok['transfer']=all(tf.loc[(a,'sparse',key),f]>tf.loc[(a,'sparse',ref),f] for a in ['time','fields','sky'] for f in ['AP','recall'])
            select.append(dict(key=key,**ok,advance=all(ok.values())))
    pd.DataFrame(select).to_csv(R/'selection.csv',index=False)
    print('Advances',sum(s['advance'] for s in select))
if __name__=='__main__':
    if 'secondary' not in sys.argv:report()
    if 'primary' not in sys.argv:repeat()
