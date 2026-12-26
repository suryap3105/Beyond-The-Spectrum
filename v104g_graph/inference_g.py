"""Paired operating and ranking uncertainty, including all matched factorial main effects."""
from base_g import *
from inference_f import distribution,weights,M,summary
KEYS=['frozen','prior_graph','prior_pair','self1','proto1','proto0','self0','permute1','broad1','sharp1','proto_pair','self_pair',MAIN,'permuted','sharp','flat_half','graph_only','replace_II_Ibc','b1111110','b1111101','b1101111']
def run():
    h,y,sp,ref=load();tab=pd.read_csv(D/'metrics.csv');rows=[];main=[];slices=[];checks=[]
    sched=pd.read_csv(B.C/'schedules.csv');g=sched[sched['mode']=='guard'].set_index('object_id').loc[h.index[sp]]
    strata={'source':h.source.to_numpy()[sp],'time':np.where(h.trigger.to_numpy()[sp]<59580,'before_2022','later'),
            'coverage':np.where(g['repeat'],'repeat',np.where(g.paired,'pair','none')),'fold':h.fold.to_numpy()[sp],
            'filter_count':np.where(g.both,'two','one')}
    for label,mask in [('sparse',sp),('combined',np.ones(len(y),bool))]:
        wc=weights(y[mask])
        for rule in ['fixed','pooled','sparse']:
            z=np.load(D/(rule+'.npz'));df=tab[(tab.group==label)&(tab.rule==rule)].set_index('key')
            cache={};tags=KEYS if label=='sparse' else ['frozen','prior_graph','prior_pair','self1','proto1',MAIN,'permuted','sharp','graph_only']
            if label=='sparse' and rule=='fixed':keys=sorted(set(tags+TRIALS))
            else:keys=tags
            for key in keys:
                a=z[key][mask];t=y[mask]
                p=distribution(t,a,wc)
                np.testing.assert_allclose(p[0],df.loc[key,M].to_numpy(float),atol=1e-10)
                cache[key]=p
                if label=='sparse' and key in tags:
                    for grouping,levels in strata.items():
                        for val in np.unique(levels):
                            use=levels==val;sel=use&(a[:,3]>=0);truth=t[sel]==2
                            slices.append(dict(key=key,rule=rule,group=grouping,level=val,total=sum(use),Ibc=sum(use&(t==2)),scored=sum(sel),
                              TP=sum(use&(t==2)&(a[:,3]==2)),FP=sum(use&(t!=2)&(a[:,3]==2)),
                              AP=ap(truth,a[sel,2]) if len(np.unique(truth))==2 else np.nan))
            pairs=[('frozen',k) for k in tags if k!='frozen']+[('permuted',MAIN),('prior_graph',MAIN),('self1','proto1'),('self0','proto0'),('permute1','proto1'),('self_pair','proto_pair'),('b1111101',MAIN),('b1101111',MAIN)]
            for parent,alt in pairs:
                if parent not in cache or alt not in cache:continue
                summary(cache[alt]-cache[parent],dict(group=label,rule=rule,base=parent,key=alt),rows)
            if label=='sparse' and rule=='fixed':
                for i,name in enumerate(TAGS):
                    delta=sum(cache[key]*(1 if key[i+1]=='1' else -1) for key in TRIALS)/64
                    summary(delta,dict(factor=name),main)
            print('Checked bootstrap',label,rule,len(keys),flush=True)
    q=table(rows,'paired');table(slices,'slices');t=table(main,'main_intervals')
    for (group,rule,key),a in q[q.base=='frozen'].groupby(['group','rule','key']):
        v=a.set_index('endpoint');criteria={}
        for name in ['AP','recall']:criteria['gain_'+name]=v.at[name,'delta']>=.01 and v.at[name,'lo']>0
        for name in ['AP','low']:criteria['preserve_'+name]=v.at[name,'lo']>=-.01
        for name in ['loss','balanced','ECE']:criteria['safe_'+name]=v.at[name,'hi']<=(.01 if name=='ECE' else .025)
        checks.append(dict(group=group,rule=rule,key=key,**criteria,all_paired=all(criteria.values())))
    table(checks,'paired_checks');print(t[t.endpoint=='AP'].round(5).to_string(index=False))
if __name__=='__main__':run()
