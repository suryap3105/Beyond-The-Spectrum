"""An early decision uses a fixed prefix and training-independent policy. Later observations are outcomes only."""
from math_m import *
from scipy.special import entr
from scipy.stats import binomtest
def ci(k,n):
    return tuple(binomtest(int(k),int(n)).proportion_ci()) if n else (np.nan,np.nan)
def describe(q,target,y):
    n=int(sum(q));good=int(sum(q&target));lo,hi=ci(good,n)
    return dict(n=n,correct=good,acc=good/n if n else np.nan,lo=lo,hi=hi,ibc=sum(q&(y==2)),ii=sum(q&(y==1)))
def decision():
    check();h,y,sp,ref=data();t=y[sp];p=h[sp];m=len(t);f=p.fold.to_numpy();ids=p.index.to_numpy(str)
    v=csv('visits');maps={k:g.set_index('oid').loc[p.index] for k,g in v.groupby('arm')}
    z=np.load(D/'pred.npz');P=np.load(D/'scores.npz');base=np.load(J/'frozen.npz')
    rng=np.random.default_rng(181206);risks=[];learned=[];choices=[];bench=[];out={};trial=[]
    for tag,nxt,alt in [('d14_3','d14_4','early_opposite'),('direct','after_first','after_opposite')]:
        w=z[tag];r=maps[tag];ok=w[:,3]>=0
        assert np.array_equal(ok,r.usable)
        conf=w[np.arange(m),np.maximum(0,w[:,3].astype(int))]
        action=w[:,3];corr=action==t
        entropy=entr(w[:,:3]).sum(1);target=3 if tag=='d14_3' else 7
        can=r.attempts.to_numpy()==target
        strata={'all':ok,'no_score':~ok,'one_band':ok&((r.g==0)|(r.r==0)).to_numpy(),'paired':ok&r.pair.to_numpy(),'two_nights':ok&r.nights.ge(2).to_numpy()}
        for cutoff in (.7,.8,.9,.95):
            for j0,name in enumerate(F.cls):strata[f'{name}_{cutoff}']=ok&(action==j0)&(conf>=cutoff)
            strata[f'any_{cutoff}']=ok&(conf>=cutoff)
        for name,q in strata.items():risks.append(dict(view=tag,subset=name,**describe(q,corr,t)))
        # The rule is fixed in advance at 0.90. It must also pass a class-specific held-out evidence check.
        stop=np.zeros(m,bool);cert=np.zeros(m,bool)
        for k in range(5):
            _,_,th,te=roles(h,k);th=p.index.isin(h.index[th])&ok;test=(f==k)&ok
            pp=P['p'+str(k)][r.idx];cut=base['cut'+str(k)]
            yy=decide(pp,cut)[:,3].astype(int);cc=pp[np.arange(m),yy]
            np.testing.assert_allclose(pp[test],w[test,:3],atol=1.e-9)
            for j0,name in enumerate(F.cls):
                q=th&(yy==j0)&(cc>=.9);n=sum(q);g=sum(q&(t==j0));lo,hi=ci(g,n)
                family=bool(n and lo>=.90)
                # A high overall accuracy can hide lost Ibc. Also require a <=10% upper miss bound.
                upper=ci(sum(q&(t==2)),sum(th&(t==2)))[1] if j0!=2 else 0.
                sel=test&(yy==j0)&(cc>=.9)
                if family:stop|=sel
                if family and upper<=.1:cert|=sel
                learned.append(dict(view=tag,fold=k,label=name,n=n,good=g,lo=lo,hi=hi,ibc_upper=upper,class_pass=family,safety=family and upper<=.1))
        for label,q in [('held_precision',stop),('protected',cert)]:
            risks.append(dict(view=tag,subset=label,**describe(q,corr,t)))
        for nexttag in (nxt,alt):
            b=z[nexttag];meta=maps[nexttag];attempted=meta.attempts.to_numpy()>r.attempts.to_numpy()
            seen=meta.measured.to_numpy()>r.measured.to_numpy()
            assert np.all(~seen|attempted)
            np.testing.assert_allclose(w[~seen],b[~seen],equal_nan=True)
            correct=b[:,3]==t
            for label,q in [('all',np.ones(m,bool)),('scoreable',ok),('high90',ok&(conf>=.9)),('lower90',ok&(conf<.9)),('unsupported',~ok),('ordinary',p.subtype.isin(['SN Ib','SN Ic']).to_numpy()),('Ibc',t==2),('class_rule',stop),('safe',cert)]:
                same=q&ok&(b[:,3]>=0)
                delta=np.log(w[same,t[same]].clip(1.e-9)/b[same,t[same]].clip(1.e-9))
                trial.append(dict(view=tag,next=nexttag,subset=label,n=sum(q),ibc=sum(q&(t==2)),attempts=sum(q&attempted),extra_flux=sum(q&seen),new_support=sum(q&~ok&(b[:,3]>=0)),fixed=sum(q&~corr&correct),broken=sum(q&corr&~correct),before=sum(q&corr),after=sum(q&correct),paired=sum(same),loss_delta=delta.mean() if len(delta) else np.nan))
            for frac in (.25,.50):
                scores={'entropy':entropy,'probability':w[:,2],'coverage':np.where(r.pair.to_numpy(),0.,1.)+entropy/2,'random':rng.random(m),'unsupported_first':np.where(ok,entropy,2.)}
                for rule,s in scores.items():
                    # Never inspect whether the next measurement succeeds before reserving a slot.
                    score=np.where(ok,s,-1.) if rule not in ('unsupported_first','random') else s
                    take=np.zeros(m,bool)
                    for k in range(5):
                        pop=can&(f==k);budget=int(np.floor(pop.sum()*frac))
                        take[queue(np.where(pop,score,np.nan),ids,budget)]=True
                    assert not (take&~can).any()
                    q=w.copy();q[take]=b[take];key=f'{nexttag}_{rule}_{int(frac*100)}';out[key]=q
                    choices.append(dict(key=key,view=tag,follow=nexttag,rule=rule,fraction=frac,reserved=sum(take),attempted=sum(take&attempted),returned=sum(take&seen),new_support=sum(~ok&(q[:,3]>=0)),fixed=sum(~corr&(q[:,3]==t)),broken=sum(corr&(q[:,3]!=t)),accuracy=np.mean(q[:,3]==t),TP=sum((q[:,3]==2)&(t==2)),FP=sum((q[:,3]==2)&(t!=2))))
                # Repeated uniform queues give a reference distribution for true calls and correct classifications.
                baseacc=sum(corr);basehits=sum((action==2)&(t==2));a=np.zeros((1000,4))
                for k in range(5):
                    u=np.flatnonzero(can&(f==k));n=int(len(u)*frac)
                    rank=np.argsort(rng.random((len(a),len(u))),axis=1)[:,:n]
                    delta=np.c_[correct.astype(int)-corr,(correct&(t==2)).astype(int)-(corr&(t==2)),attempted,seen]
                    a+=delta[u][rank].sum(1)
                for i,name in enumerate(['correct','tp','attempt','returned']):
                    v0=a[:,i]+[baseacc,basehits,0,0][i];lo,hi=np.quantile(v0,[.025,.975])
                    bench.append(dict(view=tag,follow=nexttag,fraction=frac,metric=name,mean=v0.mean(),lo=lo,hi=hi))
    table(learned,'stop');table(choices,'selection');table(bench,'random');table(trial,'acquisition')
    np.savez_compressed(D/'policies.npz',ids=ids,**out)
    a=table(risks,'risk');print(a[a.subset.isin(['all','any_0.9','held_precision','protected'])].to_string(index=False))
if __name__=='__main__':decision()
