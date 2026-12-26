"""Evaluate fixed policies on held-out development parents first. Historical archive scoring follows the lock."""
from metrics_p import *
from score import groups as retrospective
from sklearn.metrics import average_precision_score,roc_auc_score
def masks(h):
    sparse=~h.quality.values;idx=np.arange(len(h))
    a=df(R/'availability.csv').loc[h.index]
    return dict(combined=np.ones(len(h),bool),sparse=sparse,well=~sparse,main_sparse=sparse&(idx<MAIN),outside_sparse=sparse&(idx>=MAIN),
        new_sparse=sparse&~h.old.values,shared_sparse=sparse&h.old.values,
        sparse_spec=sparse&a.spec.values,sparse_no_spec=sparse&~a.spec.values,sparse_limits=sparse&a.pre_only.values,
        sparse_no_limits=sparse&~a.pre_only.values,sparse_color=sparse&a.color.values,sparse_no_color=sparse&~a.color.values)
def rotation_data(rep):
    with np.load(F/f'rot{rep:02}.npz') as b:
        assert b['stamp'].item()==B.sha(R/'design_seal.json')
        return dict(b)
def collect(h):
    pred={};seen=[];folds=[]
    for k in range(5):
        b=rotation_data(k);j=b['ix'];seen.extend(j.tolist())
        splitcheck([b[key] for key in ('tr','ca','th','ix')])
        for name,u in zip(b['names'],b['params']):
            folds.append(dict(fold=k,key=name,cut=u[2],infeasible=u[2]>1,temperature0=1/u[0],temperature1=1/u[1]))
            for key in [name]+([m+'_'+name for m in ['day30','stress']] if name in CHECK else []):
                pred.setdefault(str(key),np.full((N,4),np.nan))[j]=b[key]
    assert sorted(seen)==list(range(N))
    dump(pd.DataFrame(folds),'thresholds')
    np.savez_compressed(R/'development.npz',ids=h.index.to_numpy(str),**pred)
    return pred
def paired(h,y,pred,groups):
    rows=[]
    contrasts={'observer':['full','observer_mask','no_limits','pair_observer'],'no_limits':['no_limits_host','observer','pair_no_limits'],
               'no_limits_host':['full'],'observer_mask':['full'],'gr_balanced':['balanced'],'gr_source1':['source1'],
               'pair_gr':['pair','pair_no_limits'],'gr_direct':['direct'],'availability':['full']}
    for name in ['sparse','combined','main_sparse','outside_sparse']:
        keys=TAGS+EXTRA if name=='sparse' else list(dict.fromkeys(CHECK+TRANSFER+['no_limits_host','pair_no_limits','pair_gr','observer_mask','balanced','gr_balanced','gr_direct']))
        rows+=draws(y,pred,groups[name],name,keys,name=='sparse')
        if name=='sparse':
            for k,others in contrasts.items():rows+=draws(y,pred,groups[name],name,[k]+others,False)
    t=pd.DataFrame(rows)
    dump(t,'paired')
    return t
def errors(h,y,pred,groups):
    rows=[];cases=h[['parent','source','truth','subtype','fold','quality']].copy()
    for name in TAGS+EXTRA:
        v=pred[name]
        cases[name+'_p']=v[:,2];cases[name+'_call']=v[:,3].astype(int)
        for g,m in groups.items():
            i=m&(y!=1)
            p=v[i,2]/(v[i,2]+v[i,0]).clip(1.e-12)
            u=y[i]==2
            if not u.any():continue
            pos=m&(y==2)
            a=pred['gr'][:,3];b=v[:,3]
            rows.append(dict(key=name,group=g,n=sum(i),Ibc=sum(u),pair_AP=average_precision_score(u,p),pair_auc=roc_auc_score(u,p),
                 pair_loss=-np.log(np.where(u,p,1-p).clip(1.e-12)).mean(),Ia_to_Ibc=sum(pos&(a==0)&(b==2)),
                 released_to_II=sum(pos&(a==0)&(b==1)),Ibc_lost=sum(pos&(a==2)&(b!=2)),new_FP_Ia=sum(m&(y==0)&(a!=2)&(b==2))))
    cases.to_csv(R/'decisions.csv.gz',compression={'method':'gzip','mtime':0})
    dump(pd.DataFrame(rows),'ia_ibc')
def development():
    C.verify(R/'design_seal.json')
    h,_=cohort();y=h.truth.map(B.codes).to_numpy(int)
    pred=collect(h);groups=masks(h)
    out=evaluate_frame('development',h,y,pred,groups)
    errors(h,y,pred,groups)
    for label,k in [('temporal',30),('field',31)]:
        b=rotation_data(k);j=b['ix'];p={n:b[n] for n in b['names']}
        evaluate_frame(label,h.iloc[j],y[j],p,{g:groups[g][j] for g in ['combined','sparse','well']})
    print(out.query("group=='sparse' and key in @CHECK")[['key','TP','FP','AP','low','gates']].round(4).to_string(index=False),flush=True)
    t=paired(h,y,pred,groups)
    checks=[]
    for key in (TAGS+EXTRA)[1:]:
        c=t.query("reference=='gr' and key==@key")
        s=c.query("group=='sparse'").set_index('metric')
        a=out.query('key==@key').set_index('group')
        checks.append(dict(key=key,complete=a.at['sparse','coverage']==1,all_sparse=a.at['sparse','passes'],overall=a.at['combined','passes'],
            paired_gain=all(s.at[g,'delta']>=.01 and s.at[g,'lower']>0 for g in ['recall','AP']),
            noninferior=all(s.at[g,'lower']>=-.01 for g in ['AP','low']) and s.at['ECE','upper']<=.01 and
                         all(s.at[g,'upper']<=.025 for g in ['loss','balanced']),
            sources_agree=all(a.at[g,'AP']>out.query('group==@g and key=="gr"').AP.iat[0] for g in ['main_sparse','outside_sparse'])))
    a=pd.DataFrame(checks);a['advance']=a.iloc[:,1:].all(axis=1)
    dump(a,'selection')
    print('Advanced',a.advance.sum(),flush=True)
def refits():
    h,_=cohort();y=h.truth.map(B.codes).to_numpy(int);q=masks(h)
    rows=[]
    for rep in range(5,30):
        b=rotation_data(rep);ix=b['ix']
        for g in ['combined','sparse','main_sparse','outside_sparse']:
            z=q[g][ix]
            met={k:metric(y[ix][z],b[k][z]) for k in REFIT}
            for name in REFIT[1:]:
                rows.append(dict(key=name,group=g,rep=rep-5,**{k:met[name][k]-met['gr'][k] for k in ['AP','recall','FPR','low','loss','balanced','ECE']}))
    dump(pd.DataFrame(rows),'refits')
def archive():
    C.verify(R/'forecast_seal.json');C.verify(R/'design_seal.json')
    h,_,u,ix=B.dataset()
    with np.load(M/'unlabelled.npz') as b:
        assert np.array_equal(b['ids'],h.index[ix]) and (u[ix]<0).all()
        pred={k:b[k] for k in TAGS+EXTRA}
    data,y=B.join_labels(h,u,ix)
    g=retrospective(data,y,ix)
    g['sparse']=g['enrolled']&~data.Q_D.values[ix]
    g['well']=g['enrolled']&data.Q_D.values[ix]
    p,d=B.get_controls(data,ix)['F0']
    pred['F0']=np.column_stack([p,d])
    with np.load(D/'results/models/unlabelled.npz') as b:
        assert np.array_equal(b['ids'],data.index[ix])
        pred['prior_all']=b['host_extra_forced_limit']
    for k in CHECK+['prior_all','no_limits_host','pair_no_limits']:
        pred['F0_then_'+k]=np.where((d>=0)[:,None],pred['F0'],pred[k])
    out=evaluate_frame('archive',data.iloc[ix],y[ix],pred,{k:g[k] for k in ['enrolled','usable','sparse','well','extra','matched','usable_2025','usable_2026']})
    rows=[]
    for name in ['enrolled','sparse']:rows+=draws(y[ix],pred,g[name],name,CHECK,False)
    dump(pd.DataFrame(rows),'archive_paired')
    print(out.query("group=='enrolled' and key in ['gr','full','no_limits','F0','F0_then_full']")[['key','enrolled','supported','TP','FP','AP','gates']].round(4).to_string(index=False))
if __name__=='__main__':
    if 'late' not in sys.argv:development()
    if 'early' not in sys.argv:refits();archive()
