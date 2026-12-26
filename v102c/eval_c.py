"""Compare the fixed historical policies and equal-budget observation patterns."""
from metrics_c import *
from prepare_c import data
from budget_c import OPTIONS,choose
def groups(h):
    flag=~h.quality.values
    return dict(combined=np.ones(N,bool),sparse=flag,well=~flag,main_sparse=flag&(np.arange(N)<MAIN),additional_sparse=flag&(np.arange(N)>=MAIN))
def collect(h):
    pred={};folds=[];seen=[]
    for rep in range(5):
        with np.load(F/f'rot{rep:02}.npz') as b:
            ix=b['ix'];seen.extend(ix.tolist())
            assert np.array_equal(ix,roles(h,rep)[-1])
            for k,par in zip(b['names'],b['params']):
                pred.setdefault(str(k),np.full((N,4),np.nan))[ix]=b[k]
                folds.append(dict(fold=rep,key=k,cut=par[2],infeasible=par[2]>1,ncall=sum(b[k][:,3]==2)))
    assert sorted(seen)==list(range(N)) and all(np.isfinite(a).all() for a in pred.values())
    dump(pd.DataFrame(folds),'thresholds')
    np.savez_compressed(R/'development.npz',ids=h.index.to_numpy(str),**pred)
    return pred
def main_results():
    C.verify(R/'design_seal.json');h=records();y=h.truth.map(B.codes).to_numpy(int)
    pred=collect(h);g=groups(h)
    m=evaluate_frame('development',h,y,pred,g)
    for rep,name in [(30,'time'),(31,'field')]:
        with np.load(F/f'rot{rep:02}.npz') as b:
            ix=b['ix']
            evaluate_frame(name,h.iloc[ix],y[ix],{k:b[k] for k in CHECK},{k:g[k][ix] for k in ['combined','sparse','well']})
    rows=[]
    for name in ['sparse','combined','main_sparse','additional_sparse']:
        keys=TAGS+EXTRA if name=='sparse' else ['observer',*list(k for k in CHECK if k!='observer')]
        rows+=draws(y,pred,g[name],name,keys,name=='sparse')
    for keys in [['gr','corrected','pair_corrected','direct_color','local','observer'],['mask','corrected'],['pair_observer','pair_corrected'],['corrected_mask','corrected']]:
        rows+=draws(y,pred,g['sparse'],'sparse',keys,False)
    p=pd.DataFrame(rows)
    dump(p,'paired')
    checks=[]
    for key in (TAGS+EXTRA)[1:]:
        frame=m.query('key==@key').set_index('group')
        tab=p.query("group=='sparse' and reference=='observer' and key==@key").set_index('metric')
        checks.append(dict(key=key,complete=frame.at['sparse','coverage']==1,sparse_pass=frame.at['sparse','passes'],combined_pass=frame.at['combined','passes'],
              paired_gain=all(tab.at[k,'delta']>=.01 and tab.at[k,'lower']>0 for k in ['AP','recall']),
              noninferior=all(tab.at[k,'lower']>=-.01 for k in ['AP','low']) and tab.at['ECE','upper']<=.01 and all(tab.at[k,'upper']<=.025 for k in ['loss','balanced'])))
    x=pd.DataFrame(checks);x['advance']=x.iloc[:,1:].all(axis=1)
    dump(x,'selection')
    print(m.query("group=='sparse' and key in @CHECK")[['key','TP','FP','AP','low','loss','gates']].round(4).to_string(index=False),flush=True)
def refit():
    h=records();y=h.truth.map(B.codes).to_numpy(int);g=groups(h);rows=[]
    for rep in range(5,30):
        with np.load(F/f'rot{rep:02}.npz') as b:
            ix=b['ix']
            for grp in ['combined','sparse','main_sparse','additional_sparse']:
                sel=g[grp][ix]
                m={k:metric(y[ix][sel],b[k][sel]) for k in REPEAT}
                for k in REPEAT[2:]:
                    for base in ['gr','observer']:
                        rows.append(dict(group=grp,key=k,reference=base,rep=rep-5,**{v:m[k][v]-m[base][v] for v in ['AP','recall','low','FPR','loss','balanced','ECE']}))
    dump(pd.DataFrame(rows),'refits')
def controls():
    C.verify(R/'forecast_seal.json');C.verify(R/'design_seal.json')
    h=df(R/'external_screen.csv').query("reason=='eligible'")
    with np.load(M/'predictions.npz') as a:
        assert np.array_equal(h.index,a['ids']);pred={k:a[k] for k in a.files if k!='ids'}
    # Catalogue labels joined only to frozen predictions. No signed receipt or admission to training.
    x=h.join(df(R/'external_labels.csv'))
    assert not x.truth.eq('Ibc').any() and x.truth.notna().all()
    x['aligned']=(x.peak-x.trigger).between(-3,90)
    rows=[]
    for name,grp in [('all',np.ones(len(x),bool)),('sparse',x['sparse'].eq(True).values),('well',x['sparse'].eq(False).values),('Ia',x.truth.eq('Ia').values),('II',x.truth.eq('II').values),('peak_aligned',x.aligned.values)]:
        for key,v in pred.items():
            fp=int(sum(v[grp,3]==2));n=int(sum(grp));lo,hi=binomtest(fp,n).proportion_ci()
            rows.append(dict(group=name,key=key,n=n,FP=fp,FPR=fp/n,lower=lo,upper=hi,avg_probability=v[grp,2].mean()))
    z=pd.DataFrame(rows);dump(z,'external_fp')
    print(z.query("group=='sparse'").round(4).to_string(index=False))
def budget():
    C.verify(R/'forecast_seal.json')
    h,a,samples,e=data();y=h.truth.map(B.codes).to_numpy(int)
    z=dict(np.load(R/'budget.npz'));j=z['i'];p=j<N
    assert np.array_equal(z['names'],OPTIONS) and z['ok'].all()
    pred={};tables=[];paired=[];control=[]
    for modelname,n in [('gr',68),('observer',94)]:
        m=np.full((len(j),4,4),np.nan)
        for k in range(6):
            if k<5:
                with np.load(F/f'rot{k:02}.npz') as f:
                    ix=np.isin(j,f['ix']);par=f['params'][list(f['names']).index(modelname)]
                model=joblib.load(F/(str(k)+'_'+modelname+'.joblib'))
            else:
                ix=~p;par=np.array(json.loads((M/'parameters.json').read_text())[modelname])
                model=joblib.load(M/(modelname+'.joblib'))
            for plan in range(4):
                raw=infer(modelname,model,z['X'][ix,plan,:n])
                m[ix,plan]=score(raw,par,z['ok'][ix,plan])
        assert np.isfinite(m).all()
        pred[modelname]=m
        pv={k:m[p,i] for i,k in enumerate(OPTIONS)}
        ix=j[p]
        for grp,mask in groups(h).items():
            if grp not in ['combined','sparse','well']:continue
            g=mask[ix]
            for name,v in pv.items():tables.append(dict(model=modelname,group=grp,key=name,**metric(y[ix][g],v[g])))
            rows=draws(y[ix],pv,g,grp,OPTIONS,False)
            paired.extend([dict(model=modelname,**v) for v in rows])
        for k,name in enumerate(OPTIONS):
            fp=int(sum(m[~p,k,3]==2));control.append(dict(model=modelname,key=name,n=sum(~p),FP=fp,FPR=fp/sum(~p)))
    np.savez_compressed(R/'budget_calls.npz',i=j,**pred)
    dump(pd.DataFrame(tables),'visit_metrics');dump(pd.DataFrame(paired),'visit_paired');dump(pd.DataFrame(control),'visit_fp')
    print(pd.DataFrame(tables).query("model=='observer'")[['group','key','Ibc','TP','FP','AP','loss']].round(4).to_string(index=False))
if __name__=='__main__':
    if 'late' not in sys.argv:main_results()
    if 'early' not in sys.argv:refit();controls();budget()
