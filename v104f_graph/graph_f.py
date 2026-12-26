"""Physical channels with explicit errors, masked k-nearest neighbors, and independent GraphSAGE heads."""
from base_f import *
# Coordinates are observer-frame measurements or template summaries. Errors from the template bank are sensitivity scales.
NAMES=['first_gr','anchor_gr','lag','red_shoulder','dm15r','dm15g','rise','r_slope','g_slope','d_gr']
SETS=[[0,1,2,3,5,6,8,9],[3,4,5,6,7,8],[0,1,2,4,5,6,7,8,9]]
TOL=np.array([.22,.22,4.,.12,.4,.55,7.,.055,.075,.30])
def channels(x,points):
    z=np.full((len(x),10),np.nan);u=z.copy()
    for j,(v,e) in enumerate([(94,97),(102,107),(74,85),(75,86),(71,82),(73,84),(69,80)]):
        z[:,j]=x[:,v];u[:,j]=x[:,e]
    z[:,9]=x[:,98];u[:,9]=x[:,101]
    for i,curve in enumerate(points):
        for j,b in [(7,1),(8,0)]:
            d=curve[(curve[:,1]==b)&(curve[:,2]>=3*curve[:,3])]
            if len(d)<2:continue
            t=d[-1,0]-d[0,0]
            if t<2:continue
            z[i,j]=-2.5*np.log10(d[-1,2]/d[0,2])/t
            u[i,j]=2.5/np.log(10)*np.hypot(d[-1,3]/d[-1,2],d[0,3]/d[0,2])/t
    ok=np.isfinite(z)&np.isfinite(u)&(u>=0)
    z[~ok]=np.nan;u[~ok]=np.nan
    return z,u
def scale(z,u,tr):
    m=np.ma.median(np.ma.masked_invalid(z[tr]),axis=0).filled(0.)
    v=np.ma.std(np.ma.masked_invalid(z[tr]),axis=0).filled(0.)
    zz=((z-m)/np.maximum(v,.3*TOL)).clip(-4,4)
    rel=np.nan_to_num(1/(1+(u/TOL)**2))
    return np.nan_to_num(zz),rel
def neigh(z,r,mask,phase,phase_error,tr,cols,aware,align,k=8,control='real',seed=123):
    # Missing channels contribute neither distance nor messages. Unreliable similarities lose weight.
    w=mask[:,cols].astype(float);v=z[:,cols]
    wt=w[tr];n=w@wt.T
    a=r[:,cols] if aware else w
    b=a[tr]
    mass=a@b.T
    raw=(a*v*v)@b.T+a@(b*v[tr]*v[tr]).T-2*(a*v)@(b*v[tr]).T
    dist=np.maximum(raw,0)/np.maximum(mass,1e-10)
    avail=np.maximum(w.sum(1)[:,None],wt.sum(1)[None,:])
    dist+=1-n/np.maximum(avail,1)
    if aware:dist+=1-mass/np.maximum(n,1)
    if align:
        var=8.**2+phase_error[:,None]**2+phase_error[tr]**2 if aware else 8.**2
        dist+=((phase[:,None]-phase[tr])**2/var).clip(0,9)+np.log(var/64.)
    if control=='random':dist=np.random.default_rng(seed).random(n.shape)
    dist[(n<2)|~np.isfinite(dist)]=np.inf;dist[tr,np.arange(len(tr))]=np.inf
    near=np.argpartition(dist,k-1,axis=1)[:,:k]
    dd=np.take_along_axis(dist,near,axis=1);ids=tr[near];active=np.isfinite(dd)
    assert np.isin(ids[active],tr).all() and not ((ids==np.arange(len(v))[:,None])&active).any()
    weights=active*np.exp(-.5*dd) if aware else active.astype(float)
    if aware:
        # Both query and neighbor must support the channel. The +1 shrinks weak estimates towards a training median.
        level=weights[:,:,None]*b[near]*a[:,None,:]
        if control=='uniform':level=active[:,:,None]*wt[near]*w[:,None,:]
    else:level=weights[:,:,None]*wt[near]*w[:,None,:]
    tot=level.sum(1)
    mean=(level*v[ids]).sum(1)/(tot+(1. if aware and control!='uniform' else 1e-10))
    reliability=tot/(tot+1.)
    out=np.zeros((len(z),2*z.shape[1]));out[:,cols]=mean;out[:,np.array(cols)+z.shape[1]]=reliability
    eff=weights.sum(1)**2/np.maximum((weights**2).sum(1),1e-10)
    return out,np.column_stack([active.sum(1),eff,tot.mean(1)])
def inputs(z,u,x,tr,route,repeat,aware,phase,degree=8,control='real',salt=0):
    vals,rel=scale(z,u,tr);mask=np.isfinite(z)
    if control=='shuffle':
        rng=np.random.default_rng(712+salt)
        for j in range(len(NAMES)):
            good=tr[mask[tr,j]]
            rel[good,j]=rel[rng.permutation(good),j]
    sets=SETS if route else [list(range(10))]*3
    if control=='reverse':sets=[SETS[1],SETS[0],SETS[2]]
    out=[];summary=[];cache={}
    for i,items in enumerate(sets):
        cols=tuple(t for t in items if repeat or t!=9)
        keep=np.isin(np.arange(10),cols)
        # Fixed dimensionality, same uncertainty and presence inputs across aggregation choices.
        own=np.column_stack([vals*keep,mask*keep,rel*keep])
        if cols not in cache:
            if control=='none':cache[cols]=(np.zeros((len(vals),20)),np.zeros((len(vals),3)))
            else:cache[cols]=neigh(vals,rel,mask,x[:,70],x[:,81],tr,cols,aware,phase,degree,control,1431+salt)
        a,stats=cache[cols]
        out.append(np.column_stack([own,a]));summary.append(stats)
    return np.stack(out),np.stack(summary)
def learn(a,y,tr,weight,seed,epochs=36):
    # Batched independent sigmoids over learned ReLU([self || aggregate] W). Each head receives its own graph.
    rng=np.random.default_rng(seed)
    Y=np.eye(3)[y[tr]].T[...,None];T=a[:,tr]
    w=1/np.sqrt(np.bincount(y[tr])[y[tr]]) if weight else np.ones(len(tr))
    w=w[None,:,None]/w.sum()
    b0=logit((w*Y).sum(1,keepdims=True))
    W=rng.normal(0,.115,(3,a.shape[-1],16));b=np.zeros((3,1,16))
    V=rng.normal(0,.1,(3,16,1));pars=[W,b,V,b0]
    state=[(np.zeros_like(v),np.zeros_like(v)) for v in pars]
    for epoch in range(1,epochs+1):
        h=np.maximum(T@W+b,0.)
        dz=(expit(h@V+b0)-Y)*w
        dh=(dz@V.transpose(0,2,1))*(h>0)
        grad=[T.transpose(0,2,1)@dh+.002*W,dh.sum(1,keepdims=True),h.transpose(0,2,1)@dz+.002*V,dz.sum(1,keepdims=True)]
        adam(pars,grad,state,epoch,.008)
    return expit(np.maximum(a@W+b,0.)@V+b0)[:,:,0].T
def ensemble(a,y,tr,weight,k):
    raw=np.stack([learn(a,y,tr,weight,712530+10*k+j) for j in range(3)])
    avg=raw.mean(0);v=avg/avg.sum(1,keepdims=True)
    return v,raw
def branch_info(name,k,features,te,info):
    for i,c in enumerate(cls):
        n,e,t=features[i,te].T
        info.append(dict(key=name,fold=k,head=c,n=len(n),unconnected=sum(n==0),neighbors=n.mean(),effective=e.mean(),mass=t.mean()))
def train():
    assert digest(P/'design.json')==(P/'plan.sha256').read_text().strip()
    h,Y,sp,ref,x,s,pts=source()
    y=Y[sp];ok=s.usable.to_numpy();z,u=channels(x,pts);records=[]
    assert np.array_equal(np.isfinite(z[ok,9]),s['repeat'].to_numpy()[ok])
    save([dict(channel=n,available=np.isfinite(z[ok,j]).sum(),Ibc=sum(np.isfinite(z[ok,j])&(y[ok]==2)),median_error=np.nanmedian(u[ok,j])) for j,n in enumerate(NAMES)],'channels')
    for k in range(5):
        start=time.time();tr,ca,th,te=local_roles(h,sp,ok,k);pred={};meta=[];detail={}
        idx=np.r_[ca,th,te]
        def fit(name,a,weight,code):
            v,raw=ensemble(a,y,tr,weight,k)
            p,beta=temperature(v,y,ca)
            pred[name+'0']=v[idx];pred[name+'1']=p[idx]
            meta.append(dict(model=name,temperature=1/beta))
            if name+'1'==MAIN:
                detail['member']=raw[:,idx];detail['inputs']=a[:,te]
        for route,rep in itertools.product((0,1),repeat=2):
            for phase,aware in itertools.product((0,1),repeat=2):
                a,stats=inputs(z,u,x,tr,route,rep,aware,phase,salt=k)
                key=f'g{route}{rep}{phase}{aware}';branch_info(key,k,stats,te,records)
                for weight in (0,1):fit(key+str(weight),a,weight,key)
            a,_=inputs(z,u,x,tr,route,rep,False,False,control='none')
            for weight in (0,1):fit(f'self{route}{rep}{weight}',a,weight,'none')
        for label,degree,control in [('random',8,'random'),('uniform',8,'uniform'),('reverse',8,'reverse'),('shuffle',8,'shuffle'),('k4',4,'real'),('k16',16,'real')]:
            a,stats=inputs(z,u,x,tr,1,1,1,1,degree,control,k)
            branch_info(label,k,stats,te,records);fit(label,a,1,label)
        assert set(trial_names())<=set(pred)
        save(meta,f'temperatures{k}')
        np.savez_compressed(P/f'graph{k}.npz',idx=idx,**pred)
        np.savez_compressed(P/f'primary{k}.npz',idx=idx,**detail)
        print('Graph fold',k,len(pred),'scores',round(time.time()-start,1),'s',flush=True)
    save(records,'aggregation')
if __name__=='__main__':train()
