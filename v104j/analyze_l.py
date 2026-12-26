"""Count every scheduled event. All effect intervals pair the exact same parent."""
from policy_l import PRIMARY
from base_l import *
from inference_f import M
def main():
    h,y,sp,ref,z,ix=setup();p=h[sp];t=y[sp];m=len(p);f=p.fold.to_numpy();quota=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    assert sum(quota)==21
    prior=np.load(J/'pred.npz')
    Q=np.load(D/'pred.npz');assert np.array_equal(Q['ids'],p.index)
    pred={key:Q[key] for key in Q.files[1:]}
    names=['control','compact',PRIMARY,'flat','hier','guard','seed913']
    prop=np.diff(np.floor(np.r_[0,np.cumsum(np.bincount(f))]*21/m+.5).astype(int))
    assert min(prop)>0 and sum(prop)==21
    opts=prev.csv('features')
    direct=opts[opts.arm=='H'].set_index('oid').loc[p.index]
    g=direct.dc.notna().to_numpy();sig=direct.rate_strong.to_numpy();dev=direct.rate_ok.to_numpy()
    groups={'rate':g,'no_rate':~g,'strong':sig,'precise':dev,'trend_only':~g&direct.j_rate.notna().to_numpy(),'no_trend':~g&direct.j_rate.isna().to_numpy()}
    groups.update({'year_'+str(v):p.year.to_numpy()==v for v in p.year.unique()})
    groups.update({'fold'+str(k):f==k for k in range(5)})
    groups.update({s:p.source.to_numpy()==s for s in p.source.unique()})
    rows=[];cuts=[];change=[];checks=[];slices=[];queues=[];trials=[]
    bounds={'recall':(.6,1),'precision_083':(.7,1),'AP':(.65,1),'macro_F1':(.8,1),'loss':(.6,-1),'balanced':(.65,-1),'FPR':(.04,-1),'low':(.6,1)}
    for key,w in pred.items():
        arm,name=key.split('__')
        base=pred[arm+'__control'];ok=w[:,3]>=0;assert np.array_equal(ok,base[:,3]>=0)
        np.testing.assert_allclose(w[ok,:3].sum(axis=1),1,atol=1.e-9)
        assert (w[ok,:3]>=0).all()
        if name=='control':np.testing.assert_allclose(w,prior[arm+'__base'],equal_nan=True)
        mask=sp.copy();v=ref.copy();v[sp]=w
        for pop,use in [('sparse',sp),('combined',np.ones(len(h),bool))]:
            r=metrics(y[use],v[use])
            rows.append(dict(key=key,arm=arm,variant=name,population=pop,AP_all=average_precision_score(y[use]==2,np.nan_to_num(v[use,2],nan=-1.)),recall_II=np.mean(v[use&(y==1),3]==1),**r))
            crit={k:bool((r[k]-x)*sign>=0) for k,(x,sign) in bounds.items()}
            assert sum(crit.values())==r['gates'] and r['passes']==(all(crit.values()) and r['supported']==sum(use))
            checks.append(dict(key=key,population=pop,**crit,full=r['supported']==sum(use),passed=r['passes']))
        cuts.append(dict(key=key,proportional=frontier(t,w,f,p.index.to_numpy(str),prop)["queueTP"],**frontier(t,w,f,p.index.to_numpy(str),quota)))
        old=base[:,3];new=w[:,3]
        change.append(dict(key=key,gained=sum((new==2)&(old!=2)&(t==2)),lost=sum((new!=2)&(old==2)&(t==2)),add_fp=sum((new==2)&(old!=2)&(t!=2)),remove_fp=sum((new!=2)&(old==2)&(t!=2)),changed=sum(new!=old)))
        if arm=='H' and name in names:
            for sub,u in groups.items():
                truth=t[u];q=w[u];mask=q[:,3]>=0
                slices.append(dict(variant=name,subset=sub,n=sum(u),Ibc=sum(truth==2),supported=sum(mask),tp=sum((q[:,3]==2)&(truth==2)),fp=sum((q[:,3]==2)&(truth!=2)),AP=average_precision_score(truth[mask]==2,q[mask,2]) if sum(truth[mask]==2)>0 else np.nan))
            for k in range(5):
                sub=np.flatnonzero((f==k)&ok);order=sub[np.lexsort((p.index.to_numpy(str)[sub],-w[sub,2]))]
                for mode,volume in [('fixed',quota[k]),('proportional',prop[k])]:
                    queues.extend(dict(variant=name,fold=k,policy=mode,rank=j+1,oid=p.index[i],Ibc=t[i]==2) for j,i in enumerate(order[:volume]))
    score=table(rows,'metrics');table(cuts,'frontier');table(change,'transitions');table(checks,'gates');table(slices,'subsets');table(queues,'queues')
    g=score[score.population=='sparse'].set_index('key')
    print(g[(g.arm=='H')&g.variant.isin(names)][['TP','FP','precision_083','AP','low','macro_F1','auc_vs_Ia','auc_vs_II']].round(4).to_string(),flush=True)
    # Primary resampling units are distinct historical subjects, stratified by label.
    wt=weights(t);cache={};effects=[]
    def calc(k):
        if k not in cache:
            cache[k]=distribution(t,pred[k],wt)
            np.testing.assert_allclose(cache[k][0],g.loc[k,M].to_numpy(float),atol=1.e-9)
        return cache[k]
    def contrast(a,b):
        diff=calc(a)-calc(b);tag=dict(key=a,base=b);summary(diff,tag,effects)
        lo,hi=np.quantile(diff[1:,0],[.025,.975])
        effects.append(dict(**tag,endpoint='AP95',delta=diff[0,0],lo=lo,hi=hi,level=.95))
    for key in pred:
        arm,name=key.split('__')
        if name=='control':continue
        if arm=='H' or name==PRIMARY:contrast(key,arm+'__control')
        if name==PRIMARY:contrast(key,arm+'__compact')
    contrast('H__hier','H__flat')
    for tag in ['pooled','sparse']:contrast('H__'+PRIMARY+'_'+tag,'H__control_'+tag)
    for key in pred:
        if 'minus_' in key:contrast('H__'+PRIMARY,key)
    z=table(effects,'effects');rank=pd.DataFrame(cuts).set_index('key')
    paired=[];factor=['CC_Ia','Ibc_II','Ibc_Ia','select','uncertainty']
    designs=list(itertools.product([0,1],repeat=5))
    X=np.array([calc('H__'+''.join(map(str,x))) for x in designs])
    for n in (1,2,3,4,5):
        for subset in itertools.combinations(range(5),n):
            # Mean of the paired finite differences over every setting of the other switches.
            w=np.prod(2*np.array(designs)[:,subset]-1,axis=1)
            delta=(w[:,None,None]*X).sum(0)/2**(5-n)
            summary(delta,dict(order=n,term='*'.join(factor[i] for i in subset)),paired)
    table(paired,'factorial')
    gate=[]
    for name in g[(g.arm=='H')&(g.variant!='control')].variant:
        a='H__'+name;b='H__control';delta=z[(z.key==a)&(z.base==b)].set_index('endpoint')
        delay=all(v+'__'+name in g.index and g.at[v+'__'+name,'AP']>g.at[v+'__control','AP'] for v in ['day1','day3'])
        cases=(score[score.key==a].passes)
        rules=dict(ap_gain=delta.at['AP95','delta']>=.02,evidence=delta.at['AP95','lo']>0,prior99=delta.at['AP','lo']>0,recall=delta.at['recall','delta']>=.01 and delta.at['recall','lo']>0,low=g.at[a,'low']>g.at[b,'low'] and delta.at['low','lo']>=-.01,
                   queue=rank.at[a,'queueTP']>rank.at[b,'queueTP'],pairwise=all(g.at[a,k]>g.at[b,k] for k in ['auc_vs_Ia','auc_vs_II']),
                   calibration=all(delta.at[k,'hi']<=d for k,d in [('ECE',.01),('loss',.025),('balanced',.025)]),delay=delay,precision=rank.at[a,'joint']>0,both=cases.all())
        gate.append(dict(variant=name,**rules,advance=all(rules.values())))
    table(gate,'selection')
    print('complete',len(score),len(effects),flush=True)
if __name__=='__main__':main()
