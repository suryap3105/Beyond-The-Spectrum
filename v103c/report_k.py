"""Paired historical and transfer diagnostics. External folds contribute only false-call rates."""
from metrics_k import *
from scipy.special import betaincinv
from functools import lru_cache
import hashlib
@lru_cache(None)
def interval(hit,total,alpha):
    if not total:return np.nan,np.nan
    lo=betaincinv(hit,total-hit+1,alpha/2) if hit else 0.
    hi=betaincinv(hit+1,total-hit,1-alpha/2) if hit<total else 1.
    return lo,hi
def adjust(r,f):
    return .083*r/(.083*r+.917*f) if .083*r+.917*f>0 else np.nan
def precision(m):
    tp,fp=m['TP'],m['FP'];calls=tp+fp
    l,r=interval(tp,calls,.05)
    a,b=interval(tp,m['Ibc'],.025)
    c,d=interval(fp,m['enrolled']-m['Ibc'],.025)
    return dict(calls=calls,raw_lo=l,raw_hi=r,std_lo=adjust(a,d) if calls else np.nan,std_hi=adjust(b,c) if calls else np.nan)
def fixed_fpr(t,v):
    # Descriptive upper envelope using all tied scores. Never feed held-out cuts back into a decision rule.
    score0=v[:,2];o=np.argsort(-score0,kind='stable')
    ends=np.r_[np.diff(score0[o])!=0,True];pos=sum(t==2);neg=len(t)-pos
    tp=np.r_[0,np.cumsum(t[o]==2)[ends]];fp=np.r_[0,np.cumsum(t[o]!=2)[ends]]
    ans={}
    for pct in [1,2,4]:
        cap=int(neg*pct/100)
        j=np.flatnonzero(fp<=cap)[-1]
        ans['recall_at_'+str(pct)]=tp[j]/pos if pos else np.nan
        ans['tp_at_'+str(pct)]=tp[j]
        ans['fp_at_'+str(pct)]=fp[j]
        ans['interp_at_'+str(pct)]=np.interp(neg*pct/100,fp,tp)/pos if pos else np.nan
    return ans
def exposure(name,rep,base):
    with np.load(F/f'{name}{rep:02}.npz') as b:
        assert b['stamp'].item()==B.sha(R/'policy_seal.json')
        idx=b['ix'];ctrl=b['ctrl']
        for key,v in zip(b['keys'],b['outputs']):base[str(key)]=v
    return idx,ctrl
def fetch(rep,stages):
    z={}
    for name in stages:ix,ex=exposure(name,rep,z)
    return ix,ex,z
def assemble(reps,stages):
    n=MAIN if min(reps)==32 else N
    pred={};seen=[];out={}
    for rep in reps:
        ix,ctrl,z=fetch(rep,stages);seen.extend(ix.tolist())
        for key,v in z.items():
            pred.setdefault(key,np.full((n,4),np.nan))[ix]=v[:len(ix)]
            if len(ctrl):out.setdefault(key,[]).append(v[len(ix):])
    assert sorted(seen)==list(range(n))
    assert all(np.isfinite(v).all() for v in pred.values())
    return pred,{k:np.stack(v) for k,v in out.items()}
def measure(pred,y,groups):
    rows=[];gates=[]
    for name,grp in groups.items():
        t=y[grp]
        if not len(t) or not (t==2).any():continue
        for key,v in pred.items():
            m=metric(t,v[grp]);valid=evaluate(m)
            rows.append(dict(group=name,key=key,**m,**precision(m),**bounds(t,v[grp]),**fixed_fpr(t,v[grp])))
            if name in ['combined','sparse']:
                for k,(t0,dir0) in GATES.items():
                    gates.append(dict(group=name,key=key,metric=k,value=m[k],threshold=t0,passed=valid[k]))
    return pd.DataFrame(rows),pd.DataFrame(gates)
def thresholds(stages):
    for suffix in ['cut','calls']:
        t=pd.concat([pd.read_csv(F/f'{name}{rep:02}_{suffix}.csv') for name in stages for rep in range(5)],ignore_index=True)
        dump(t,'threshold_'+suffix)
        if suffix=='calls':
            m=t.groupby(['key','cell']).agg(rotations=('rep','size'),no_feasible=('infeasible','sum'),empty=('calls',lambda a:sum(a==0)),
                disabled=('disabled','sum'),disabled_ibc=('disabled_Ibc','sum'),Ibc=('Ibc','sum'),missed_top=('top_class_missed','sum'),TP=('TP','sum'),FP=('FP','sum')).reset_index()
            dump(m,'feasibility')
def external(out):
    # Assign each outside identity to one rotation by a deterministic hash, avoiding five counts per object.
    n=len(K.a)
    f=np.array([int(hashlib.sha256(('103c|'+oid).encode()).hexdigest()[:8],16)%5 for oid in K.a.index])
    sparse=K.a['sparse'].eq(True).values
    assert not df(D/'external_labels.csv').reindex(K.a.index).truth.eq('Ibc').any()
    rows=[]
    for key,p in out.items():
        for name,g in [('all',np.ones(n,bool)),('sparse',sparse),('well',~sparse)]:
            z=p[f,np.arange(n)][g,3]==2;rates=(p[:,g,3]==2).mean(1)
            lo,hi=interval(sum(z),len(z),.05)
            rows.append(dict(group=name,key=key,n=len(z),FP=sum(z),FPR=z.mean(),lower=lo,upper=hi,fold_min=rates.min(),fold_max=rates.max()))
    dump(pd.DataFrame(rows),'external_fp')
def transfer(stages):
    tables=[]
    for r,name in [(30,'time'),(31,'field0')]:
        ix,_,p=fetch(r,stages)
        for key,v in p.items():
            for g,j in [('combined',np.ones(len(ix),bool)),('sparse',~K.q[ix])]:
                tables.append(dict(test=name,group=g,key=key,**metric(K.y[ix][j],v[j])))
    for r,name in [(32,'all_fields'),(37,'sky_sectors')]:
        p,_=assemble(range(r,r+5),stages)
        n=len(next(iter(p.values())))
        for k,v in p.items():
            for g,j in [('combined',np.ones(n,bool)),('sparse',~K.q[:n])]:
                tables.append(dict(test=name,group=g,key=k,**metric(K.y[:n][j],v[j])))
    dump(pd.DataFrame(tables),'transfer')
def refits(stages):
    rows=[]
    for rep in range(5,30):
        ix,_,p=fetch(rep,stages)
        for label in ['combined','sparse','sparse_main','sparse_added']:
            g=K.group_masks()[label][ix]
            if not (K.y[ix][g]==2).any():continue
            m={key:metric(K.y[ix][g],v[g]) for key,v in p.items()}
            for k,v in m.items():
                ref=tag(k.split('__')[0])
                if k!=ref:
                    rows.append(dict(rep=rep-5,group=label,key=k,reference=ref,**{f:v[f]-m[ref][f] for f in ['AP','recall','low','loss','balanced','ECE','FPR']}))
    dump(pd.DataFrame(rows),'refits')
def reliability(p):
    rows=[]
    for key,v in p.items():
        for label,j in K.group_masks().items():
            if label not in ['sparse','well','unpaired','short_paired','repeat_sparse']:continue
            z=v[j,2];t=K.y[j]==2
            for k in range(10):
                sel=np.minimum(9,(z*10).astype(int))==k
                if not sel.any():continue
                lo,hi=interval(sum(t[sel]),sum(sel),.05)
                rows.append(dict(group=label,key=key,bin=k,n=sum(sel),pred=z[sel].mean(),rate=t[sel].mean(),lo=lo,hi=hi))
    dump(pd.DataFrame(rows),'reliability')
if __name__=='__main__':
    K.init()
    stages=['fixed','special']
    for name in stages:C.verify(R/(name+'_seal.json'))
    pred,out=assemble(range(5),stages)
    m,gates=measure(pred,K.y,K.group_masks())
    dump(m,'metrics');dump(gates,'gates')
    np.savez_compressed(R/'heldout.npz',ids=K.ids[:N],**pred)
    print('Policies',len(pred),'max sparse gates',m.query("group=='sparse'").gates.max(),flush=True)
    thresholds(stages);external(out);transfer(stages);refits(stages);reliability(pred)
