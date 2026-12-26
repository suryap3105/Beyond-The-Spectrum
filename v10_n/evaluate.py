"""Post-fit only. No cohort tag or YSE class participates in fitting, fusion or cutoffs."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score,roc_auc_score
from cohorts import P,R,OUT,K,roster


def at_budget(target,score,budget):
    ok=np.isfinite(score)
    i=np.flatnonzero(ok); i=i[np.argsort(-score[i],kind='stable')]
    end=np.r_[np.diff(score[i])!=0,True]
    tp=np.cumsum(target[i])[end];fp=np.cumsum(~target[i])[end]
    feasible=np.flatnonzero(fp<=budget)
    return int(tp[feasible[-1]]) if len(feasible) else 0


def measure(y,a,decision=None):
    pos=y==2
    nneg=sum(~pos);n=sum(pos);b=int(nneg*56/1410)
    ok=np.isfinite(a[:,3])
    score=a[:,3]
    p=a[:,:3]
    assert n>0 and nneg>0
    np.testing.assert_allclose(p[ok].sum(1),1,atol=1.e-7)
    dec=np.where(score>=a[:,4],2,(p[:,1]>p[:,0]).astype(int)) if decision is None else decision
    alert=(dec==2)
    tp=sum(pos&alert);fp=sum(~pos&alert)
    tpr=tp/n;fpr=fp/nneg
    den=.083*tpr+.917*fpr
    ll=-np.log(p[ok,y[ok]].clip(1.e-12))
    ar=at_budget(pos,score,b)
    ss=score[ok];ix=np.argsort(-ss,kind='stable')
    tie=np.r_[np.diff(ss[ix])!=0,True]
    want=np.ceil(.60*n)
    cost=min(np.cumsum(~pos[ok][ix])[tie][np.cumsum(pos[ok][ix])[tie]>=want],default=np.nan)
    q=p[ok,2]
    return dict(n=len(y),scored=ok.sum(),ibc=n,neg=nneg,scaled_budget=b,tp_scaled=ar,
      recall_scaled=ar/n,tp12=at_budget(pos,score,12),tp32=at_budget(pos,score,32),
      tp56=at_budget(pos,score,56),recall56=at_budget(pos,score,56)/n,fp_for_60=cost,
      AP=average_precision_score(pos[ok],ss),prob_AP=average_precision_score(pos[ok],q),
      TP=tp,FP=fp,recall=tpr,fpr=fpr,precision=tp/(tp+fp) if tp+fp else np.nan,
      precision083=.083*tpr/den if den else np.nan,macro_f1=f1_score(y,dec,labels=[0,1,2],average='macro'),
      loss=ll.mean(),balanced_loss=np.mean([ll[y[ok]==j].mean() for j in range(3)]),
      brier=np.mean((pos[ok]-q)**2),ece=np.abs(np.bincount((q*10).astype(int).clip(0,9),weights=q-pos[ok])).sum()/len(q),
      recall_II=np.mean(dec[y==1]==1),cc_to_ia=sum((y>0)&(dec==0)),
      cc_auc=roc_auc_score(y[ok]>0,1-p[ok,0]),ibc_first=sum(pos[ok]&(p[ok].argmax(1)==2)))


def contrast(y,x,z):
    # Fixed estimates, paired resampling by parent and true class. Include ties as a block.
    rng=np.random.default_rng(P['seed'])
    w=np.ones((P['bootstrap']+1,len(y)),np.int16)
    for j in range(3):
        a=np.flatnonzero(y==j)
        w[1:,a]=rng.multinomial(len(a),np.ones(len(a))/len(a),len(w)-1)
    def rep(s):
        idx=np.flatnonzero(np.isfinite(s))
        i=idx[np.argsort(-s[idx],kind='stable')]
        last=np.r_[np.diff(s[i])!=0,True]; t=y[i]==2
        parts=[]
        for batch in np.array_split(w,20):
            v=batch[:,i]
            total=v.cumsum(1)[:,last]; tp=(v*t).cumsum(1)[:,last]
            fp=total-tp
            ap=(np.diff(tp,axis=1,prepend=0)*tp/np.maximum(1,total)).sum(1)/tp[:,-1]
            r=np.where(fp<=int(56*sum(y!=2)/1410),tp,0).max(1)/sum(y==2)
            parts.append(np.c_[ap,r])
        return np.vstack(parts)
    delta=rep(x)-rep(z)
    result={}
    for name,d in zip(['AP','recall'],delta.T):
        lo,hi=np.quantile(d[1:],[.025,.975])
        result.update({name:d[0],name+'_lo':lo,name+'_hi':hi})
    return result


def report(out):
    h,Y,sp,dense=roster()
    meta=pd.read_csv(out/'order.csv')
    ys=pd.read_csv(out/'matched.csv',index_col='oid')
    pred=dict(np.load(out/'estimates.npz'))
    original=np.load(K/'pred.npz')
    ids=h.index[sp]
    old=original['H']
    assert np.array_equal(ids,original['ids'])
    missed=set(pd.read_csv(R/'v10_m/results/remaining52.csv').oid)
    check=np.isin(ids,list(missed))
    assert sum(check)==52 and (Y[sp][check]==2).all()
    def get(domain,arm,key,idx):
        sel=meta[(meta.domain==domain)&(meta.view==arm)].reset_index().set_index('oid').loc[idx]['index']
        return pred[key][sel.values]
    tt=Y[sp]
    base=np.c_[old[:,:3],old[:,2],np.nan*np.ones((len(tt),2))]
    common={k:get('sparse','initial',k,ids) for k in pred}
    common['H']=base
    common['H_direct']=np.c_[original['direct'][:,:3],original['direct'][:,2],np.nan*np.ones((len(tt),2))]
    common['full_joint']=get('sparse','full','joint',ids)
    common['full_fusion']=get('sparse','full','fusion',ids)
    common['full_H']=np.c_[original['all90'][:,:3],original['all90'][:,2],np.nan*np.ones((len(tt),2))]
    old_dec={'H':old[:,3],'H_direct':original['direct'][:,3],'full_H':original['all90'][:,3]}
    rows=[];comparisons=[];deltas=[];cases=[];individual=[];strata=[]
    def add(group,y,key,v,d=None):
        rows.append(dict(group=group,model=key,**measure(y,v,d)))
    def diff(group,y,models,a,b):
        x=models[a][:,3];z=models[b][:,3]
        ok=np.isfinite(x)&np.isfinite(z)
        comparisons.append(dict(group=group,a=a,b=b,n=sum(ok),**contrast(y[ok],x[ok],z[ok])))
    env=pd.read_csv(out/'hosts.csv',index_col=0).loc[ids]
    for name,a in common.items():
        d=old_dec.get(name)
        add('sparse',tt,name,a,d)
        for subset,sel in [('host_available',env.active.values),('no_host',~env.active.values)]:
            add(subset,tt[sel],name,a[sel],d[sel] if d is not None else None)
        if d is None:
            d=np.where(a[:,3]>=a[:,4],2,(a[:,1]>a[:,0]).astype(int))
        both=dense.copy()
        both[sp]=np.c_[a[:,:3],d]
        combo=np.c_[both[:,:3],both[:,2],np.zeros((len(h),2))]
        add('combined_probability',Y,name,combo,both[:,3])
        for mode in (['frozen'] if name in old_dec else ['transfer56','transfer12','preserve_H']):
            alert=(d==2) if mode in ('frozen','transfer56') else a[:,3]>=a[:,5]
            ref=old[:,3]==2
            if mode=='preserve_H':alert|=ref
            t=tt==2
            deltas.append(dict(model=name,rule=mode,tp=sum(t&alert),fp=sum(~t&alert),
                new_tp=sum(t&alert&~ref),lost_tp=sum(t&ref&~alert),new_fp=sum(~t&alert&~ref),
                removed_fp=sum(~t&ref&~alert),from52=sum(alert&check),
                targets=' '.join(h.loc[ids[alert&check],'parent'])))
        for k in range(5):
            i=h.fold.values[sp]==k
            strata.append(dict(fold=k,model=name,tp=sum((d[i]==2)&(tt[i]==2)),
              fp=sum((d[i]==2)&(tt[i]!=2)),ibc=sum(tt[i]==2),n=sum(i)))
        individual.append(pd.DataFrame(dict(oid=ids,model=name,p_Ia=a[:,0],p_II=a[:,1],p_Ibc=a[:,2],
                             score=a[:,3],decision=d,cut56=a[:,4],cut12=a[:,5])))
        for j in np.flatnonzero(check):
            cases.append(dict(oid=ids[j],parent=h.loc[ids[j],'parent'],subtype=h.loc[ids[j],'subtype'],
                    model=name,host=env.active.iloc[j],score=a[j,3],decision=d[j],
                    top=np.argmax(a[j,:3]) if np.isfinite(a[j,3]) else -1,
                    pooled_fp_at_score=sum((tt!=2)&(a[:,3]>=a[j,3])) if np.isfinite(a[j,3]) else np.nan))
    for x,b in [('fusion','joint'),('fusion','H'),('joint','shape'),('pairwise','shape'),
            ('student','joint'),('student','soft_student'),('ssl','joint'),('all','fusion'),
            ('full_joint','joint'),('full_fusion','fusion'),('evidence','omit_selection')]:
        diff('sparse',tt,common,x,b)
    host_ok=env.active.values
    diff('host_available',tt[host_ok],{k:v[host_ok] for k,v in common.items()},'fusion','joint')
    y=ys.label.to_numpy(int)
    ext={}
    # Lock all six variations to the same parents and same non-host components.
    for letter,view,model in [('A','A','joint'),('B','B','joint'),('C','C','joint'),('D','C','shared'),
                            ('E','E','joint'),('F','C','student'),('host_only','C','host_shared'),
                            ('ssl','C','ssl'),('soft_only','C','soft_student')]:
        a=ext[letter]=get('yse',view,model,ys.index)
        add('YSE',y,letter,a)
        for tag,sel in [('YSE_extra',ys.additional>0),('YSE_2nights',ys.two_nights)]:
            add(tag,y[sel],letter,a[sel])
    for l,b in [('A','B'),('B','C'),('D','C'),('E','C'),('F','C'),('F','soft_only'),('ssl','C')]:
        diff('YSE',y,ext,l,b)
    dense_ids=meta.loc[meta.view=='masked','oid'].values
    dy=h.loc[dense_ids,'truth'].map(dict(Ia=0,II=1,Ibc=2)).to_numpy()
    dt={}
    for l,arm,key in [('B','full','joint'),('C','masked','joint'),('D','masked','fusion'),
                      ('F','masked','student'),('host_only','masked','host'),('ssl','masked','ssl')]:
        a=dt[l]=get('dense',arm,key,dense_ids);add('dense_spec',dy,l,a)
        for_host=meta.query("view=='masked'").set_index('oid').loc[dense_ids].host.values
        add('dense_spec_host',dy[for_host],l,a[for_host])
    for l in ('B','D','F','ssl'):diff('dense_spec',dy,dt,l,'C')
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'paired.csv',index=False)
    pd.DataFrame(deltas).to_csv(out/'changes.csv',index=False)
    pd.DataFrame(cases).to_csv(out/'cases52.csv',index=False)
    pd.DataFrame(strata).to_csv(out/'rotations.csv',index=False)
    pd.concat(individual).to_csv(out/'sparse_scores.csv',index=False)
    np.savez_compressed(out/'information.npz',yse_ids=ys.index.to_numpy(str),dense_ids=dense_ids.astype(str),
        **{'yse_'+k:a for k,a in ext.items()},**{'dense_'+k:a for k,a in dt.items()})
    print(pd.DataFrame(rows).query("group=='YSE' or (group=='sparse' and model in ['H','fusion','joint'])")
          [['group','model','TP','FP','tp_scaled','tp56','AP','precision083','macro_f1']].round(4).to_string(index=False))


if __name__=='__main__':report(OUT)
