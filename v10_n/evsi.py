"""One remaining visit, chronological stopping rule. Restricted to demonstrated information gains."""
import numpy as np
import pandas as pd
from scipy.special import entr
from cohorts import OUT,joblib,roster
from physical import evidence,EXT,t4
from evaluate import measure

COST=.005
EDGES=np.array([-1.,0.,1.,2.,3.,4.,5.,6.,8.,11.,15.,20.,30.,50.,80.,140.,240.])

def plan(p,w,mu,noise,penalty):
    # Marginalize a binned predictive measurement over a class-conditional draw distribution.
    sd=np.hypot(noise,.2*mu)
    cdf=t4((EDGES[:,None,None]*noise-mu)/sd)
    cdf=(cdf*w).sum(2)
    cond=np.diff(cdf,axis=0,prepend=0.,append=1.).clip(0,1)
    joints=cond*p
    gain=joints[:,2]-penalty*joints[:,:2].sum(1)
    baseline=max(0.,p[2]-penalty*p[:2].sum())
    value=np.maximum(0.,gain).sum()-baseline
    prob=joints.sum(1)
    posterior=joints/prob[:,None].clip(1.e-15)
    ig=entr(p).sum()-(prob*entr(posterior).sum(1)).sum()
    return value,ig,posterior


def run(out):
    effects=pd.read_csv(out/'paired.csv')
    g=effects.query("(group=='dense_spec' and a=='B' and b=='C') or (group=='sparse' and a=='full_joint' and b=='joint')").copy()
    g['passes']=(g.AP_lo>0)&(g.recall>=0)
    g.to_csv(out/'scheduler_gate.csv',index=False)
    if not g.loc[g.group=='dense_spec','passes'].item():return
    # Dense parents have detection records only. This is an optimistic retrospective test.
    h,Y,sp,_=roster()
    _,full,limits,dense,_,_=joblib.load(out/'observed.joblib')
    v=np.load(out/'information.npz')
    bank=np.load(out/'bank.npz')['flux'].transpose(1,2,0).copy()
    init=v['dense_C'];ids=v['dense_ids']
    policies=['no_extra','first','entropy','evsi']
    scores={name:init.copy() for name in policies}
    rows=[]
    for i,o in enumerate(ids):
        d=dense[o][1];t0=d[0,0]
        p=init[i,:3];cut=init[i,4];lam=cut/(1-cut)
        dust=h.at[o,'MWEBV']
        weight=evidence(bank,d,limits[o],dust,t0,True).reshape(3,-1)
        weight/=weight.sum(1,keepdims=True).clip(1.e-90)
        assert np.max(abs(weight.sum(1)-1))<1.e-6
        # Deterministic equal-mass quadrature per class for rapid online decisions.
        nodes=np.array([np.searchsorted(w.cumsum(),(np.arange(64)+.5)/64) for w in weight])
        weight=np.full(nodes.shape,1./64)
        selected=set()
        for j in range(len(full[o])):
            t,b=full[o][j,:2]
            if t<d[-1,0]+.25: continue
            if t>t0+90 or len(selected)==3:break
            # The archive supplies recorded detections. The forecast allows non-detections too.
            time=t-t0+60; k=int(time);b=int(b)
            mean=bank[k,b]+(time-k)*(bank[min(k+1,150),b]-bank[k,b])
            mean=mean.reshape(3,-1)*10**(-.4*EXT[b]*dust)
            mean=np.take_along_axis(mean,nodes,axis=1)
            same=d[d[:,1]==b,3]
            noise=np.median(same if len(same) else d[:,3])
            value,ig,post=plan(p,weight,mean,noise,lam)
            # No candidate outcome, future cadence or realized error is used in the offer.
            for name,take in [('first',True),('entropy',ig>.025),('evsi',value>COST)]:
                if name in selected or not take: continue
                selected.add(name)
                f=full[o][j,2]
                forecast=post[np.searchsorted(EDGES,f/noise)]
                scores[name][i,:3]=forecast
                scores[name][i,3]=forecast[2]
                rows.append(dict(oid=o,method=name,age=t-t0,band=b,predicted_noise=noise,
                    evsi=value,entropy=ig,fp_penalty=lam,cost=COST))
    y=Y[h.index.get_indexer(ids)]
    audit=pd.DataFrame(rows);audit.to_csv(out/'schedule.csv',index=False)
    table=[]
    for name,x in scores.items():
        spent=sum(audit.method==name)
        dec=x[:,3]>=x[:,4]
        unit=init[:,4]/(1-init[:,4])
        utility=sum(dec*np.where(y==2,1.,-unit))-COST*spent
        table.append(dict(method=name,visits=spent,utility=utility,**measure(y,x)))
    pd.DataFrame(table).to_csv(out/'scheduler.csv',index=False)
    np.savez_compressed(out/'scheduler.npz',ids=ids,**scores)


if __name__=='__main__':run(OUT)
