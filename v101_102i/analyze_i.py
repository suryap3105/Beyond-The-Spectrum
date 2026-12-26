"""Count all scheduled objects, including unsupported outcomes. Keep paired identities."""
from base_i import *
from inference_f import distribution,weights,summary
from scipy.stats import binomtest
def metrics(y,w):
    v=U.metric(y,w);ok=w[:,3]>=0;t=y[ok];a=w[ok,:3]
    for j,c in enumerate(F.cls):
        v['loss_'+c]=-np.log(a[t==j,j].clip(1e-12)).mean()
        if j<2:
            m=(t==j)|(t==2);r=a[m,2]/(a[m,2]+a[m,j]).clip(1e-12)
            v['auc_vs_'+c]=auc(t[m]==2,r)
    return v
def main():
    lock();h,Y,sp,ref=load();y=Y[sp];p=h[sp];z=np.load(D/'timing.npz')
    v=csv('visits');groups={k:g.set_index('oid').loc[p.index] for k,g in v.groupby('arm')}
    assert np.array_equal(z['ids'],p.index)
    wc=weights(y);rows=[];effects=[];slices=[];diff=[];tr=[];changes=[];cost=[]
    cache={}
    for key,t in groups.items():
        base=key.split('_')[0]+'_'+MAIN if '_' in key else MAIN
        a=z[key];b=z[base];u=groups[base];both=t.equal180&u.equal180
        assert np.array_equal(a[:,3]>=0,t.usable) and t.spent.max()<=6 and t.elapsed.max()<=90.00001
        mask=t.seconds.notna()&u.seconds.notna()
        cost.append(dict(key=key,base=base,known=sum(mask),seconds_new=t.seconds[mask].sum(),seconds_old=u.seconds[mask].sum(),equal180=sum(both),unknown=sum(t.missing_cost),
             spent=t.spent.sum(),diff_visit=t.spent.sum()-u.spent.sum(),changed=sum(t.selected!=u.selected),elapsed_med=t.elapsed.median()))
        for name,sub in [('all',np.ones(len(p),bool)),('equal180',both.to_numpy()),('Ibc',y==2)]:
            for item in ('usable','paired','repeat','precise'):
                g=t[item].to_numpy()&sub;l=u[item].to_numpy()&sub
                add=sum(g&~l);lost=sum(l&~g)
                diff.append(dict(key=key,base=base,subset=name,measure=item,n=sum(sub),before=sum(l),after=sum(g),gain=add,lost=lost,pp=100*(add-lost)/sum(sub),
                   paired_p=binomtest(add,add+lost).pvalue if add+lost else 1.))
        for group,mask in [('sparse',sp),('combined',np.ones(len(h),bool))]:
            w=ref.copy();w[sp]=a
            rows.append(dict(key=key,base=base,group=group,**metrics(Y[mask],w[mask])))
        for sub,use in [('equal180',both.to_numpy()),('shared',(a[:,3]>=0)&(b[:,3]>=0)),('ALeRCE',p.source.to_numpy()=='ALeRCE'),('BTSbot',p.source.to_numpy()=='BTSbot')]:
            for role,pred in [('reference',b),('intervention',a)]:
                slices.append(dict(key=key,base=base,subset=sub,role=role,**metrics(y[use],pred[use])))
        for i in np.flatnonzero((a[:,3]==2)!=(b[:,3]==2)):
            changes.append(dict(key=key,base=base,oid=p.index[i],source=p.source.iloc[i],truth=F.cls[y[i]],before=b[i,3],after=a[i,3]))
        if key!=base:
            for tag in [key,base]:
                if tag not in cache:cache[tag]=distribution(y,z[tag],wc)
            summary(cache[key]-cache[base],dict(key=key,base=base),effects)
        tr.append(dict(key=key,base=base,kept=sum((y==2)&(a[:,3]==2)&(b[:,3]==2)),gain=sum((y==2)&(a[:,3]==2)&(b[:,3]!=2)),
            lost=sum((y==2)&(a[:,3]!=2)&(b[:,3]==2)),false_gain=sum((y!=2)&(a[:,3]==2)&(b[:,3]!=2)),false_lost=sum((y!=2)&(a[:,3]!=2)&(b[:,3]==2))))
    table(changes,'altered');table(cost,'budget');table(tr,'transitions');table(effects,'paired_timing')
    t=table(rows,'timing_metrics');table(slices,'slices');f=table(diff,'coverage')
    print(t[t.group=='sparse'][['key','supported','supported_Ibc','TP','FP','AP','macro_F1','low','gates']].round(4).to_string(index=False),flush=True)
    print(f.query("key in ['auto','d1g5c0'] and subset=='all'").round(4).to_string(index=False))
    assert len(t)==76
    more=[]
    for key,base in [('ext','eig'),('Ib','eig'),('Ic','eig'),('eig','prior'),('eig','shuffle'),('eig','d1g3c0'),('eig',GUARD)]+[(k,'eig') for k in ['newIb','newIc','shortIb','outside','allNew']]:
        summary(cache[key]-cache[base],dict(key=key,base=base),more)
    table(more,'paired_ablation')
    factors=[]
    for j,key in enumerate(['five_day_floor','sparse_fit','local_trajectory']):
        scores=[cache['eig']]+[cache['r'+format(i,'03b')] for i in range(1,8)]
        contrast=sum((1 if i&(4>>j) else -1)*s for i,s in enumerate(scores))/4
        summary(contrast,dict(factor=key),factors)
    table(factors,'factorial')
if __name__=='__main__':main()
