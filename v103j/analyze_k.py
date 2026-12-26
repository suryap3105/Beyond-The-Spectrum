"""Count every scheduled event. All effect intervals pair the exact same parent."""
from base_k import *
from inference_f import M
def main():
    h,y,sp,ref,z,ix=setup();p=h[sp];t=y[sp];m=len(p);f=p.fold.to_numpy();quota=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    assert sum(quota)==21
    prior=np.load(J/'pred.npz')
    pred={};bundle={}
    for source,path in [('expert','pred'),('core','base_pred'),('physics','physical_pred')]:
        a=np.load(D/(path+'.npz'));assert np.array_equal(a['ids'],p.index)
        for key in a.files[1:]:
            new=key if source=='expert' else 'H__'+source+'_'+key
            pred[new]=a[key];bundle[new]=source
    opts=csv('features')
    var={a:b.set_index('oid').loc[p.index] for a,b in opts.groupby('arm') if a in ARMS}
    direct=var['H'];g=direct.dc.notna().to_numpy();sig=direct.rate_strong.to_numpy();dev=direct.rate_ok.to_numpy()
    host=csv('hosts').set_index('oid').loc[p.index]
    groups={'rate':g,'no_rate':~g,'strong':sig,'precise':dev,'trend_only':~g&direct.j_rate.notna().to_numpy(),'no_trend':~g&direct.j_rate.isna().to_numpy(),'host':host.available.to_numpy(),'no_host':~host.available.to_numpy()}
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
            rows.append(dict(key=key,branch=bundle[key],arm=arm,variant=name,population=pop,AP_all=average_precision_score(y[use]==2,np.nan_to_num(v[use,2],nan=-1.)),recall_II=np.mean(v[use&(y==1),3]==1),**r))
            crit={k:bool((r[k]-x)*sign>=0) for k,(x,sign) in bounds.items()}
            assert sum(crit.values())==r['gates'] and r['passes']==(all(crit.values()) and r['supported']==sum(use))
            checks.append(dict(key=key,population=pop,**crit,full=r['supported']==sum(use),passed=r['passes']))
        cuts.append(dict(key=key,**frontier(t,w,f,p.index.to_numpy(str),quota)))
        old=base[:,3];new=w[:,3]
        change.append(dict(key=key,gained=sum((new==2)&(old!=2)&(t==2)),lost=sum((new!=2)&(old==2)&(t==2)),add_fp=sum((new==2)&(old!=2)&(t!=2)),remove_fp=sum((new!=2)&(old==2)&(t!=2)),changed=sum(new!=old)))
        if arm=='H':
            for sub,u in groups.items():
                truth=t[u];q=w[u];mask=q[:,3]>=0
                slices.append(dict(variant=name,subset=sub,n=sum(u),Ibc=sum(truth==2),supported=sum(mask),tp=sum((q[:,3]==2)&(truth==2)),fp=sum((q[:,3]==2)&(truth!=2)),AP=average_precision_score(truth[mask]==2,q[mask,2]) if sum(truth[mask]==2)>0 else np.nan))
            for k in range(5):
                sub=np.flatnonzero((f==k)&ok);order=sub[np.lexsort((p.index.to_numpy(str)[sub],-w[sub,2]))]
                queues.extend(dict(variant=name,fold=k,rank=j+1,oid=p.index[i],Ibc=t[i]==2) for j,i in enumerate(order[:quota[k]]))
    score=table(rows,'metrics');table(cuts,'frontier');table(change,'transitions');table(checks,'gates');table(slices,'subsets');table(queues,'queues')
    g=score[score.population=='sparse'].set_index('key')
    print(g[(g.arm=='H')&g.variant.isin(['compact','B','only_measured','only_signal'])][['TP','FP','AP','low','auc_vs_Ia','auc_vs_II']].round(4).to_string(),flush=True)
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
        if arm=='H' and name!='control':
            contrast(key,'H__control')
            if bundle[key]=='expert' and name!='B':contrast(key,'H__B')
        if arm!='H' and name in ('compact','augmented','B','B_pruned','only_measured','only_signal','strip','all_rates_out','soft_rate','gate_signal','uncut'):
            contrast(key,arm+'__control')
    for a,b in [('compact','uncut'),('compact','no_pair_rate'),('compact','slopes'),('augmented','compact'),('soft_rate','measured'),('by_precision','measured'),('by_signal','measured'),('physics_host_bounded','physics_host_noz'),('physics_free_bounded','physics_free_proxy'),('physics_free_bound_mismatch','physics_free_bounded')]:
        contrast('H__'+a,'H__'+b)
    effects=table(effects,'effects');rank=pd.DataFrame(cuts).set_index('key')
    gate=[]
    for name in g[(g.arm=='H')&(g.variant!='control')].variant:
        a='H__'+name;b='H__control';delta=effects[(effects.key==a)&(effects.base==b)].set_index('endpoint')
        delay=all(v+'__'+name in g.index and g.at[v+'__'+name,'AP']>g.at[v+'__control','AP'] for v in ['day1','day3'])
        rules=dict(ap_gain=delta.at['AP95','delta']>=.02,evidence=delta.at['AP95','lo']>0,prior99=delta.at['AP','lo']>0,recall=delta.at['recall','delta']>=.01 and delta.at['recall','lo']>0,low=g.at[a,'low']>g.at[b,'low'] and delta.at['low','lo']>=-.01,queue=rank.at[a,'queueTP']>rank.at[b,'queueTP'],pairwise=all(g.at[a,k]>g.at[b,k] for k in ['auc_vs_Ia','auc_vs_II']),calibration=all(delta.at[k,'hi']<=d for k,d in [('ECE',.01),('loss',.025),('balanced',.025)]),delay=delay,operational=not name.startswith('physics_host'))
        gate.append(dict(variant=name,**rules,advance=all(rules.values())))
    table(gate,'selection')
    print('complete',len(score),len(effects),flush=True)
if __name__=='__main__':main()
