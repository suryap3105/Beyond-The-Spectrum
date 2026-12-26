"""Sensitivity of simulated optimal filter to hypothetical i-band measurement noise."""
from timing_n import *
from grid_n import curves as responses
def run():
    lock();h,y,sp,ref,_,curves,cost=parent_data();p=h[sp];ids=p.index.to_numpy(str)
    prior=train_prior(h,y,sp)[sp];grid=bank()[0]
    v=csv('timing');v=v[(v.context=='extra')&(v.policy=='prefix')].set_index('oid').loc[ids]
    g=csv('gains');g=g[(g.seed==186)&(g.context=='extra')]
    G0=g.pivot(index='oid',columns='slot',values='bits').reindex(ids).fillna(0).to_numpy()
    rows=[];loss=[]
    for b,a in zip('gri',responses()):
        w,t=a.T
        for z in [.006,.18]:
            u=(w>=2800*(1+z))&(w<=9800*(1+z))
            loss.append(dict(band=b,z=z,missing_fraction=1-np.trapz(t[u]/w[u],w[u])/np.trapz(t/w,w)))
    table(loss,'throughput')
    for i,o in enumerate(ids):
        if not v.ready.iat[i] or max(G0[i])==0:continue
        a,_=curves[o];sel=np.fromstring(v.selected.iat[i],sep=' ',dtype=int)
        d=th.observed(a,sel,0,True);e=p.at[o,'MWEBV']
        w,l,ess=conditional(likelihood(grid,d,e));post=softmax(np.log(prior[i])+.35*(l-l.max()))
        ix=compressed(w,n=32);elapsed=a[sel[-1],0]-a[0,0];span=90-elapsed
        tm=elapsed+np.clip((LO+np.minimum(HI,span))/2,0,max(0,span))
        # Only i. Three forecast times times four noise multipliers.
        flt=np.array([2,5,8]);rep=np.tile(flt,4)
        mu=forward(grid,tm[rep].clip(0,90),BAND[rep],e,ix.ravel()).reshape(len(rep),3,-1)
        valid=np.isfinite(mu);frac=valid.mean(2).min(1);mu=np.nan_to_num(mu)
        factors=[1.,1.5,2.,3.]
        noise=np.repeat(factors,3)*np.median(d[:,3])
        sd=np.hypot(noise[:,None,None],.16*mu)
        edges=noise[:,None]*np.array([-2.,0.,1.,2.,3.,5.,8.,12.,20.,35.,60.,100.,180.,320.])
        cdf=stdtr(4,(edges[:,None,None,:]-mu[:,:,:,None])/sd[:,:,:,None])
        cdf=(cdf*valid[:,:,:,None]).sum(2)/np.maximum(1,valid.sum(2))[:,:,None]
        pdf=np.maximum(0,np.diff(cdf,axis=2,prepend=0.,append=1.))
        q=pdf*post[None,:,None];mix=q.sum(1);posterior=q[:,2]/mix.clip(1.e-30)
        gain=entropy(post[2])-(mix*entropy(posterior)).sum(1)
        assert np.min(gain)>-1.e-9 and np.max(gain)<=entropy(post[2])+1.e-9
        gain=np.where((frac>=.8)&(LO[rep]<span),gain.clip(0),0.)
        np.testing.assert_allclose(gain[:3],G0[i,flt],atol=1.e-10)
        for j,factor in enumerate(factors):
            x=G0[i].copy();x[flt]=gain[3*j:3*j+3];r=x.argmax()
            rows.append(dict(oid=o,factor=factor,slot=r,band='gri'[BAND[r]],bits=x[r],gain=x[r]-max(x[REAL])))
    t=table(rows,'design')
    print(t.groupby(['factor','band']).size(),csv('throughput'),flush=True)
if __name__=='__main__':run()
