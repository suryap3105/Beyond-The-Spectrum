"""Separate measurement and training uncertainty, selective risks and class-conditional prediction sets."""
from common_h import *
from predict_h import VARY
RISK=['entropy','model','flux','combined','by_cell']
TARGETS=[.8,.9,.95,1.]
U_NAMES=['model','flux','interaction','total','lower','upper','vote','model_nominal','flux_nominal']
def quantile(x,a):
    rank=int(np.ceil((len(x)+1)*(1-a)))
    return 1. if rank>len(x) else np.sort(x)[rank-1]
def sets(p,ca,ix,truth,cell,local,alpha=.10):
    # Apply to raw crossed scores only. No labels from ca have entered the classifiers or the scores.
    result=np.zeros((len(ix),3),bool)
    for i in range(3):
        use=truth==i
        assert use.any()
        for g in range(4):
            m=use&(cell[ca]==g)
            j=(cell[ix]==g)
            r=m if local and m.sum()>=10 else use
            bound=quantile(1-p[ca[r],i],alpha)
            result[j,i]=1-p[ix[j],i]<=bound
    return result
def uncertainty_fold(b,h):
    ca=b['cal_pos'];ix=b['ix_pos'];id0=b['pos']
    assert np.array_equal(id0[ca],b['ca']) and np.array_equal(id0[ix],b['ix'])
    g=K.cell[id0];t=K.y[b['ca']]
    raw=b['bank_'+h].astype(float)[1:,1:].mean((0,1))
    u=b[h+'_unc'];fail=1.-b['mc_ok'].mean(0)
    probs=raw.clip(1.e-12,1.)
    entropy=-(probs*np.log(probs)).sum(1)/np.log(3)
    s=dict(entropy=entropy,model=u[:,0],flux=u[:,1],combined=entropy+2*u[:,3]+fail)
    s['by_cell']=s['combined']
    retained=np.zeros((len(RISK),len(TARGETS),len(ix)),bool)
    for n,name in enumerate(RISK):
        score=s[name]
        for k,target in enumerate(TARGETS):
            if target==1:
                retained[n,k]=True
                continue
            for cell in range(4):
                # Small calibration cells borrow a pooled uncertainty limit without viewing test labels.
                local=ca[g[ca]==cell];j=g[ix]==cell
                train=local if name=='by_cell' and len(local)>=20 else ca
                limit=np.quantile(score[train],target,method='higher')
                retained[n,k,j]=score[ix[j]]<=limit
    assert np.all(retained[:,:-1]<=retained[:,1:])
    cover=np.stack([sets(raw,ca,ix,t,g,local) for local in [False,True]])
    return u[ix],fail[ix],retained,cover
def build():
    check('forecast')
    lock('risk_policy',[R/'forecast_seal.json',P/'risk_h.py'])
    init()
    arrays={'ids':K.ids[:N]}
    for name in VARY:
        u=np.zeros((N,9));fail=np.zeros(N);accepted=np.zeros((len(RISK),len(TARGETS),N),bool);cover=np.zeros((2,N,3),bool)
        seen=[]
        for k in range(5):
            b=read(F/f'fold{k:02}.npz');j=b['ix'];seen.extend(j.tolist())
            u[j],fail[j],accepted[:,:,j],cover[:,j]=uncertainty_fold(b,name)
        assert sorted(seen)==list(range(N))
        arrays.update({name+'_unc':u,name+'_unsupported':fail,name+'_accept':accepted,name+'_set':cover})
    write(R/'risk.npz',**arrays,methods=RISK,targets=TARGETS)
    lock('risk',[R/'risk_policy_seal.json',R/'risk.npz'])
def summarize(pred):
    b=read(R/'risk.npz');assert np.array_equal(b['ids'],K.ids[:N])
    groups=K.group_masks();rows=[];ranges=[];decisions=[];conf=[];calibration=[]
    for name in VARY:
        v=pred[name+'_cross'];u=b[name+'_unc'];fail=b[name+'_unsupported'];a=b[name+'_accept']
        cost=v[:,3]!=K.y
        for label,mask in groups.items():
            y=K.y[mask];jbc=y==2;d=v[mask,3];scores=v[mask,2];unc=u[mask]
            for group,use in [('all',y>=0),('Ibc',jbc),('errors',cost[mask]),('correct',~cost[mask])]:
                if not use.any():continue
                z=unc[use]
                variance=np.mean(z[:,:3]**2,axis=0);frac=variance/max(variance.sum(),1.e-15)
                rows.append(dict(key=name,group=label,subset=group,n=len(z),model_fraction=frac[0],flux_fraction=frac[1],
                    interaction_fraction=frac[2],mean_width=np.mean(z[:,5]-z[:,4]),mixed_call=np.mean((z[:,6]>0)&(z[:,6]<1)),
                    any_failed=np.mean(fail[mask][use]>0),mean_failed=np.mean(fail[mask][use]),**{k:z[:,i].mean() for i,k in enumerate(U_NAMES)}))
            for k,rule in enumerate(RISK):
                for t,target in enumerate(TARGETS):
                    supported=a[k,t,mask]
                    good=supported&(d==2);tp=sum(good&jbc);fp=sum(good&~jbc)
                    n=sum(supported)
                    decisions.append(dict(key=name,group=label,rule=rule,target=target,n=len(y),accepted=n,coverage=n/len(y),
                       Ibc=sum(jbc),abstain_Ibc=sum(jbc&~supported),TP=tp,FP=fp,recall=tp/sum(jbc),FPR=fp/sum(~jbc),
                       precision=tp/(tp+fp) if tp+fp else np.nan,selective_error=sum(supported&(d!=y))/n if n else np.nan,
                       missed_or_wrong=1-sum(supported&(d==y))/len(y)))
            for i,label2 in enumerate(['class','class_coverage']):
                z=b[name+'_set'][i,mask];sizes=z.sum(1);hit=z[np.arange(len(y)),y]
                for typ,who in [('all',y>=0),('Ia',y==0),('II',y==1),('Ibc',y==2)]:
                    if not who.any():continue
                    valid=hit[who];size=sizes[who];lo,hi=Q.interval(sum(valid),len(valid),.05)
                    conf.append(dict(key=name,group=label,rule=label2,truth=typ,n=sum(who),coverage=valid.mean(),lower=lo,upper=hi,
                        avg_size=size.mean(),singleton=np.mean(size==1),empty=np.mean(size==0),all_three=np.mean(size==3),
                        correct_singleton=sum(valid&(size==1)),retained_Ibc=sum((size==1)&z[who,2]&(y[who]==2))))
            for m,key in enumerate([name,name+'_cross']):
                prob=pred[key][mask,2]
                for i in range(10):
                    a0=(np.minimum((10*prob).astype(int),9)==i)
                    if not a0.any():continue
                    lo,hi=Q.interval(sum(jbc[a0]),sum(a0),.05)
                    calibration.append(dict(key=key,group=label,bin=i,n=sum(a0),pred=prob[a0].mean(),observed=jbc[a0].mean(),lo=lo,hi=hi))
            # Equal-count diagnostic strata are retrospective. No bin feeds the rejection rule.
            for var,col in [('model',0),('measurement',1),('total',3)]:
                for level,p in enumerate(np.array_split(np.argsort(unc[:,col],kind='stable'),4)):
                    ranges.append(dict(key=name,group=label,var=var,quartile=level+1,n=len(p),error=np.mean(d[p]!=y[p]),
                         mean_sd=unc[p,col].mean(),brier=np.mean((scores[p]-jbc[p])**2),Ibc=sum(jbc[p]),calls=sum(d[p]==2)))
    for x,key in [(rows,'variance'),(decisions,'selective_risk'),(conf,'prediction_sets'),(ranges,'uncertainty_risk'),(calibration,'reliability')]:dump(x,key)
if __name__=='__main__':build()
