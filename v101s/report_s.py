"""Evaluate each frame on its own parent denominator. Outcomes from the opened archive follow the prediction lock."""
from uncertainty import *
from experiment import F,M,bag
from score import groups as retrospective
def collect(h,o):
    predictions={};bridge={};folds=[];used=[]
    for k in range(5):
        with np.load(F/f'outer{k}.npz') as b:
            assert b['stamp'].item()==B.sha(R/'design_seal.json')
            for mask,key in zip(roles(h,k),['train','cal','th','ix']):assert np.array_equal(mask,b[key])
            ix=b['ix'];used.extend(ix)
            for tag,p in zip(b['names'],b['params']):
                predictions.setdefault(str(tag),np.full((len(h),4),np.nan))[ix]=b[tag]
                folds.append(dict(fold=k,key=tag,threshold=p[2],infeasible=p[2]>1,T0=1/p[0],T1=1/p[1]))
                if 'bridge_'+tag in b:bridge.setdefault(str(tag),np.full((len(o),4),np.nan))[b['legacy_ids']]=b['bridge_'+tag]
    assert sorted(used)==list(range(len(h)))
    assert all(np.isfinite(t).all() for t in predictions.values())
    pd.DataFrame(folds).to_csv(R/'thresholds.csv',index=False)
    return predictions,bridge
def archive_results():
    C.verify(R/'forecast_seal.json')
    full,_,unseen,ix=B.dataset()
    with np.load(M/'unlabelled.npz') as b:
        assert np.array_equal(b['ids'],full.index[ix]) and np.all(unseen[ix]<0)
        p={k:b[k] for k in b.files if k!='ids'}
    with np.load(D/'results/models/unlabelled.npz') as b:
        assert np.array_equal(b['ids'],full.index[ix])
        p['legacy']=b['gr'];p['prior_all']=b['host_extra_forced_limit']
    h,y=B.join_labels(full,unseen,ix)
    groups=retrospective(h,y,ix)
    groups['sparse']=groups['enrolled']&~h.Q_D.values[ix]
    groups['well']=groups['enrolled']&h.Q_D.values[ix]
    pp,d=B.get_controls(h,ix)['F0']
    p['F0']=np.column_stack([pp,d])
    for key in ['legacy','prior_all','uniform','shared_only','transport','balance','thin','full','matched']:
        p['F0_then_'+key]=np.where((d>=0)[:,None],p['F0'],p[key])
    return h.iloc[ix],y[ix],p,{k:groups[k] for k in ['enrolled','usable','sparse','well','extra','matched','usable_2025','usable_2026']}
def bounds(y,arr):
    good=arr[:,3]>=0
    if not (y[good]==2).any() or not (y[good]!=2).any():return {}
    p=arr[good,2]
    j=np.argsort(-p,kind='stable');end=np.r_[np.diff(p[j])!=0,True]
    tp=np.cumsum(y[good][j]==2)[end];fp=np.cumsum(y[good][j]!=2)[end]
    rec=tp/sum(y==2);fpr=fp/sum(y!=2)
    pr=.083*rec/(.083*rec+.917*fpr)
    return dict(max_recall_both=np.max(rec[(fpr<=.04)&(pr>=.70)],initial=0),min_fpr_60=np.min(fpr[rec>=.60],initial=np.inf),
                max_std_precision_60=np.max(pr[rec>=.60],initial=0))
def evaluate_frame(name,h,y,preds,groups):
    rows=[];gates=[];errors=[]
    for grp,m in groups.items():
        t=y[m]
        assert (t>=0).all()
        for tag,v in preds.items():
            x=v[m]
            me=metric(t,x)
            if 'AP' in me:
                passed=evaluate(me)
                for k,(threshold,direction) in GATES.items():gates.append(dict(group=grp,key=tag,gate=k,value=me[k],threshold=threshold,passed=passed[k]))
            n=me['TP']+me['FP']
            ci=binomtest(me['TP'],n).proportion_ci() if n else (np.nan,np.nan)
            rows.append(dict(group=grp,key=tag,**me,**bounds(t,x),calls=n,raw_precision_lower=ci[0],raw_precision_upper=ci[1]))
            if tag in ['uniform','shared_only','full','legacy','thin','transport','F0_then_full','F0'] and grp in ('original','sparse','combined','enrolled','held'):
                for typ in np.unique(h.subtype.values[m].astype(str)):
                    a=h.subtype.values[m].astype(str)==typ
                    errors.append(dict(group=grp,key=tag,subtype=typ,parents=sum(a),Ibc=sum(t[a]==2),Ia_calls=sum(x[a,3]==0),II_calls=sum(x[a,3]==1),
                                       Ibc_calls=sum(x[a,3]==2),rejected=sum(x[a,3]<0)))
    df0=pd.DataFrame(rows)
    for key,tbl in [('metrics',df0),('gates',pd.DataFrame(gates)),('errors',pd.DataFrame(errors))]:tbl.to_csv(R/(name+'_'+key+'.csv'),index=False)
    return df0
def stability(h,y):
    import experiment
    experiment.init()
    assert experiment.h.index.equals(h.index)
    rows=[]
    for i in range(25):
        with np.load(F/f'boot{i:02}.npz') as b:
            for mask,key in zip(bag(i%5,i),['train','cal','th','ix']):assert np.array_equal(mask,b[key])
            for group,use in [('sparse',~h.quality.values[b['ix']]),('combined',np.ones(len(b['ix']),bool))]:
                m={k:metric(y[b['ix'][use]],b[k][use]) for k in b['names']}
                for key in ['full','shared_only']:
                    rows.append(dict(rep=i,fold=i%5,key=key,group=group,**{field:m[key][field]-m['uniform'][field] for field in ['TP','FP','AP','low','recall','loss','balanced','FPR']}))
    pd.DataFrame(rows).to_csv(R/'refits.csv',index=False)
def main():
    C.verify(R/'design_seal.json');C.verify(R/'forecast_seal.json')
    h=df(R/'parents.csv');o=base()
    y=h.truth.map(B.codes).to_numpy(int);q=h.quality.values
    preds,bridge=collect(h,o)
    groups=dict(combined=np.ones(len(h),bool),sparse=~q,well=q,shared=h.old.values,new=~h.old.values,
        shared_sparse=h.old.values&~q,new_sparse=~h.old.values&~q,strict_start=h.strict_start.values,strict_time=h.strict_time.values,
        original=h.original.values,bts=h.bts_id.values,non_bts=~h.bts_id.values,
        prehistory_sparse=~q&h.has_pretrigger_history.values,clean_start_sparse=~q&~h.has_pretrigger_history.values)
    for yr in sorted(h.year.unique()):groups['sparse_'+str(yr)]=~q&(h.year.values==yr)
    d=evaluate_frame('development',h,y,preds,groups)
    oy=o.truth.map(B.codes).to_numpy(int)
    b=evaluate_frame('bridge',o,oy,bridge,dict(combined=o.clean.values,original=o.original.values,sparse=~o.Q_D.values,original_sparse=o.original.values&~o.Q_D.values))
    for k,name in [(5,'seasons'),(6,'field')]:
        with np.load(F/f'outer{k}.npz') as a:
            j=a['ix']
            evaluate_frame(name,h.iloc[j],y[j],{key:a[key] for key in a['names']},dict(held=np.ones(len(j),bool),sparse=~q[j],well=q[j]))
    stability(h,y)
    print('Development and stability scored',flush=True)
    u,t,p,g=archive_results()
    z=evaluate_frame('archive',u,t,p,g)
    print('Retrospective archive scored',flush=True)
    pair=draws(y,preds,~q,'sparse',TAGS+EXTRA+['legacy','legacy_recal'],True)
    keys=['uniform','full','shared_only','transport','balance','thin','legacy']
    for name in ['combined','shared_sparse','new_sparse']:pair+=draws(y,preds,groups[name],name,keys,False)
    for name,m in [('original',o.original.values),('sparse',~o.Q_D.values)]:pair+=draws(oy,bridge,m,'bridge_'+name,keys,False)
    for name in ['enrolled','sparse']:pair+=draws(t,p,g[name],'archive_'+name,keys,False)
    paired=pd.DataFrame(pair);paired.to_csv(R/'paired.csv',index=False)
    for n in ['smd','balance','matches']:
        pd.concat([pd.read_csv(F/(n+str(k)+'.csv')) for k in range(7)]).to_csv(R/(n+'.csv'),index=False)
    info={}
    for name,v in [('sparse',d[d.group=='sparse']),('combined',d[d.group=='combined']),('reference',b[b.group=='original']),('archive',z[z.group=='enrolled'])]:
        info[name]=dict(policies=len(v),all_gates_full_support=int(v.passes.sum()),full_gates=int(v[v.key=='full'].gates.iloc[0]))
    for group in ['sparse','combined','bridge_original']:
        v=paired[paired.group.eq(group)&paired.key.eq('full')].set_index('metric')
        better=all(v.loc[k,'delta']>=.01 and v.loc[k,'lower']>0 for k in ['AP','recall'])
        ni=all(v.loc[k,'lower']>=-.01 for k in ('AP','low')) and all(v.loc[k,'upper']<=lim for k,lim in [('ECE',.01),('loss',.025),('balanced',.025)])
        info[group+'_paired']=dict(gains=bool(better),noninferiority=bool(ni))
    info.update(verified_receipts=False,independently_registered=False,new_qualification_Ibc=0,minimum=100,paired_V97_loss_upper=None,open_V11=False)
    (R/'readiness.json').write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':main()
