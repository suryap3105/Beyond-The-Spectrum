"""Only score frozen comparisons, always with the original denominator."""
import fit_a as W
from fit_a import *
def fetch(k):
    with np.load(F/f'v{k:02}.npz') as f:
        assert f['stamp'].item()==B.sha(R/'fit_seal.json')
        return f['ix'],dict(zip(f['keys'],f['values']))
def join(k0):
    n=U.MAIN if k0==32 else N
    p={};seen=[]
    for k in range(k0,k0+5):
        j,o=fetch(k);seen.extend(j.tolist())
        for key,v in o.items():p.setdefault(key,np.full((n,4),np.nan))[j]=v
    assert sorted(seen)==list(range(n)) and all(np.isfinite(v).all() for v in p.values())
    return p
def detail(y,v):
    m=U.metric(y,v)
    return {**m,**Q.precision(m),**Q.fixed_fpr(y,v),**U.H.bounds(y,v)}
def masks():
    g=K.group_masks();v=df(R/'original_visits.csv').reindex(W.h.index,fill_value=0)
    g.update(changed=(v.new_det+v.new_forced>0).values,new_pair=(v.n0.eq(0)&v.n1.gt(0)).values,
        new_repeat=(v.repeat0.eq(False)&v.repeat1.eq(True)).values,now_well=v.well1.eq(True).values,
        forced=v.new_forced.gt(0).values,more_det=v.new_det.gt(0).values)
    return g
def report(p,t):
    rows=[];gates=[];mistakes=[];classes=[];changes=[]
    g=masks()
    with np.load(U.A/'heldout.npz') as old:
        assert np.array_equal(old['ids'],K.ids[:N])
        miss=~np.any([old[k][:,3]==2 for k in old.files if k!='ids'],axis=0)
    legacy=U.read(U.R/'heldout.npz')
    assert np.array_equal(legacy.pop('ids'),K.ids[:N])
    miss4=miss&~np.any([x[:,3]==2 for x in legacy.values()],axis=0)
    assert sum(miss4&g['sparse']&(t==2))==56
    for model in POL:np.testing.assert_allclose(p[model+'__baseline'],legacy[model],rtol=0,atol=1e-9)
    for group,j in g.items():
        if len(np.unique(t[j]))<3:continue
        for key,v in p.items():
            base=p[key.split('__')[0]+'__baseline'];m=detail(t[j],v[j])
            rows.append(dict(key=key,group=group,**m))
            if group in ['combined','sparse']:
                for name,flag in U.evaluate(m).items():gates.append(dict(key=key,group=group,metric=name,value=m[name],limit=U.GATES[name][0],passed=flag))
                for code,typ in enumerate(B.CL):
                    sel=j&(t==code)
                    classes.append(dict(key=key,group=group,truth=typ,n=sum(sel),loss=-np.log(v[sel,code].clip(1e-12)).mean(),
                       own=v[sel,code].mean(),Ia=sum(v[sel,3]==0),II=sum(v[sel,3]==1),Ibc=sum(v[sel,3]==2)))
            a=base[:,3]==2;b=v[:,3]==2;pos=t==2
            changes.append(dict(group=group,key=key,gained=sum(j&pos&~a&b),lost=sum(j&pos&a&~b),added_false=sum(j&~pos&~a&b),
                removed_false=sum(j&~pos&a&~b),recovered56=sum(j&pos&miss4&b),tp=sum(j&pos&b),fp=sum(j&~pos&b)))
    outputs(rows,'metrics');outputs(gates,'gates');outputs(classes,'class_loss');outputs(changes,'changes')
    cuts=pd.concat([pd.read_csv(F/f'v{k:02}.csv') for k in range(42)])
    outputs(cuts,'thresholds')
    print(pd.DataFrame(rows).query("group=='sparse'")[['key','TP','FP','AP','low','loss','balanced','ECE','gates']].round(4).to_string(index=False),flush=True)
    return pd.DataFrame(rows).set_index(['group','key'])
def transfer(t):
    groups=K.group_masks();rows=[];rep=[]
    for k,test in [(30,'time'),(31,'field0'),(32,'fields'),(37,'sky')]:
        if k<=31:j,p=fetch(k)
        else:p=join(k);j=np.arange(U.MAIN if k==32 else N)
        for name in ['sparse','combined']:
            pick=groups[name][j]
            for key,v in p.items():rows.append(dict(test=test,group=name,key=key,**detail(t[j][pick],v[pick])))
    for k in range(5,30):
        j,p=fetch(k)
        for name in ['sparse','combined','sparse_main','sparse_added']:
            pick=groups[name][j];y=t[j][pick]
            if len(np.unique(y))<3:continue
            m={key:U.metric(y,v[pick]) for key,v in p.items()}
            for key,v in m.items():
                base=key.split('__')[0]+'__baseline'
                if key==base:continue
                rep.append(dict(rep=k-5,group=name,key=key,**{f:v[f]-m[base][f] for f in ['AP','low','recall','FPR','loss','balanced','ECE']}))
    outputs(rows,'transfer');outputs(rep,'refits')
    return pd.DataFrame(rows).set_index(['group','test','key'])
def effects(t,p,j,branch):
    # Two-factor effects on identical parent resamples. Only original test parents supply labels.
    y=t[j];n=len(y);rng=np.random.default_rng(102204);ids=np.arange(n)
    cnt=np.ones((1001,n),np.int16)
    for k in range(1,1001):cnt[k]=np.bincount(B.resample(rng,y,ids),minlength=n)
    def vectors(name):
        a=p[branch+'__'+name][j];r=K.ranks(y,a[:,2],cnt)
        loss=-np.log(a[ids,y].clip(1e-12));d=(a[:,3]==2)
        return np.column_stack([r,cnt@(d&(y==2)).astype(float)/sum(y==2),cnt@(d&(y!=2)).astype(float)/sum(y!=2),
                cnt@loss/n,cnt@(loss/(3*np.bincount(y)[y]))])
    b,x,z,w=[vectors(key) for key in ARMS]
    rows=[]
    for name,q in [('training',.5*(x-b+w-z)),('photometry',.5*(z-b+w-x)),('interaction',w-x-z+b)]:
        for i,f in enumerate(['AP','low','recall','FPR','loss','balanced']):
            lo,hi=np.quantile(q[1:,i],[.005,.995] if f=='AP' else [.025,.975])
            rows.append(dict(branch=branch,factor=name,metric=f,delta=q[0,i],lower=lo,upper=hi))
    return rows
def compare(t,p,m,xf):
    g=masks();rows=[];tests=[];factor=[]
    for branch in POL:
        stub=branch+'__';base=stub+'baseline'
        keys=[base]+[k for k in p if k.startswith(stub) and k!=base]
        factor+=effects(t,p,g['sparse'],branch)
        for cohort in ['sparse','combined','sparse_main','sparse_added','changed','sparse_no_pair','short_paired','repeat_sparse']:
            seq=keys if cohort in ['sparse','combined'] else [base,stub+'training',stub+'information',stub+'both',stub+'fixed_full']
            rows+=U.H.draws(t,p,g[cohort],cohort,seq,False)
            if cohort=='sparse':
                for a,b in [('information','both'),('training','both'),('detections','information'),('fixed_det','fixed_full')]:
                    rows+=U.H.draws(t,p,g[cohort],cohort,[stub+a,stub+b],False)
    frame=pd.DataFrame(rows);outputs(rows,'paired');outputs(factor,'effects')
    for branch in POL:
        base=branch+'__baseline'
        for arm in ['training','information','both']:
            key=branch+'__'+arm;ok=dict(support=True,absolute=True,gains=True,noninferior=True)
            for name in ['sparse','combined']:
                target=m.loc[(name,key)]
                z=frame[(frame.group==name)&(frame.reference==base)&(frame.key==key)].set_index('metric')
                ok['support']&=target.coverage==1
                ok['absolute']&=target.passes
                ok['gains']&=all(z.loc[f,'delta']>=.01 and z.loc[f,'lower']>0 for f in ['AP','recall'])
                ok['noninferior']&=all(z.loc[f,'lower']>=-.01 for f in ['AP','low']) and z.loc['ECE','upper']<=.01 and all(z.loc[f,'upper']<=.025 for f in ['loss','balanced'])
            ok['sources']=all(m.loc[(g0,key),f]>m.loc[(g0,base),f] for g0 in ['sparse_main','sparse_added'] for f in ['AP','recall'])
            ok['transfer']=all(xf.loc[('sparse',g0,key),f]>xf.loc[('sparse',g0,base),f] for g0 in ['time','fields','sky'] for f in ['AP','recall'])
            tests.append(dict(key=key,**ok,advance=all(ok.values())))
    outputs(tests,'selection');print('Advances',sum(k['advance'] for k in tests))
def run():
    check('forecast');W.init()
    p=join(0);t=W.y[:N]
    U.write(R/'heldout.npz',ids=W.ids[:N],**p)
    m=report(p,t);xf=transfer(t);compare(t,p,m,xf)
if __name__=='__main__':run()
