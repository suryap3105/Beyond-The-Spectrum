"""Finite-action experimental design and direct-only replay on a recorded stream."""
from post_n import *
from base_h import parent_data
import timing_h as th
LO=np.repeat([0.,2.,5.],3);HI=np.repeat([2.,5.,10.],3)
BAND=np.tile(np.arange(3),3);REAL=np.flatnonzero(BAND!=2)
CONTEXT={'extra':(7,0),'replace':(6,0),'delay1':(7,1),'delay3':(7,3)}
def entropy(x):
    x=np.clip(x,0,1)
    return (entr(x)+entr(1-x))/np.log(2.)
def forecast(grid,d,e,pri,elapsed,span):
    w,l,ess=conditional(likelihood(grid,d,e))
    post=softmax(np.log(pri)+.35*(l-l.max()))
    ix=compressed(w,n=32)
    tm=elapsed+np.clip((LO+np.minimum(HI,span))/2,0,max(0,span))
    mu=forward(grid,tm.clip(0,90),BAND,e,ix.ravel()).reshape(9,3,-1)
    valid=np.isfinite(mu);frac=valid.mean(2).min(1)
    mu=np.nan_to_num(mu)
    noise=np.array([np.median(d[d[:,1]==b,3]) if (d[:,1]==b).any() else np.median(d[:,3]) for b in BAND])
    sd=np.hypot(noise[:,None,None],.16*mu)
    edges=noise[:,None]*np.array([-2.,0.,1.,2.,3.,5.,8.,12.,20.,35.,60.,100.,180.,320.])
    cdf=stdtr(4,(edges[:,None,None,:]-mu[:,:,:,None])/sd[:,:,:,None])
    cdf=(cdf*valid[:,:,:,None]).sum(2)/np.maximum(1,valid.sum(2))[:,:,None]
    pdf=np.maximum(0,np.diff(cdf,axis=2,prepend=0.,append=1.))
    q=pdf*post[None,:,None];mix=q.sum(1);posterior=q[:,2]/mix.clip(1.e-30)
    gain=entropy(post[2])-(mix*entropy(posterior)).sum(1)
    assert np.min(gain)>-1.e-9 and np.max(gain)<=entropy(post[2])+1.e-9
    gain=np.where((frac>=.8)&(LO<span),gain.clip(0),0.)
    return gain,frac,post[2],edges,posterior
def eligible(a,last,delay):
    idx=np.arange(last+1,len(a))
    dt=a[idx,0]-a[last,0]-delay
    ok=(dt>=0)&(a[idx,0]-a[0,0]+delay<=90)
    return idx[ok],dt[ok]
def actions(a,last,delay):
    idx,dt=eligible(a,last,delay);b=a[idx,1];same=b==a[last,1]
    def head(j):return int(j[0]) if len(j) else -1
    ordinary={'first':head(idx),'same':head(idx[same]),'opposite':head(idx[~same])}
    targets=np.full(9,-1,int)
    for r in REAL:targets[r]=head(idx[(dt>=LO[r])&(dt<HI[r])&(b==BAND[r])])
    return ordinary,targets
def receipt(a,j):return bool(j>=0 and not a[j,4] and np.isfinite(a[j,2]))
def request_index(gain,rate,kind):
    score=rate if kind=='availability' else gain if kind=='information' else gain*rate
    return int(REAL[np.argmax(score[REAL])]) if max(score[REAL])>0 else -1
def run():
    lock();h,y,sp,ref,_,curves,cost=parent_data();p=h[sp];ids=p.index.to_numpy(str);m=len(ids)
    old=prev.csv('visits');prior=train_prior(h,y,sp)[sp]
    frozen={tag:q.set_index('oid').loc[ids].selected.to_list() for tag,q in old.groupby('arm')}
    g=bank()[0];g2=bank(812)[0]
    schedule=[];logs=[];rates0=[]
    for context,(n,delay) in CONTEXT.items():
        prefixes=[];controls=[];slots=[];can=np.zeros(m,bool);got=np.zeros((m,9));remaining=np.zeros(m)
        for i,o in enumerate(ids):
            a,_=curves[o];sel=th.choose(a,cost[o],MAIN,delay)[0][:n]
            if delay==0:assert frozen['direct'][i].split()[:n]==list(map(str,sel))
            can[i]=len(sel)==n;prefixes.append(sel)
            remaining[i]=90-(a[sel[-1],0]-a[0,0])-2*delay
            rules,targets=actions(a,sel[-1],delay)
            if not can[i]:
                targets[:]=-1;rules={k:-1 for k in rules}
            controls.append(rules);slots.append(targets);got[i]=[receipt(a,j) for j in targets]
        rate=np.zeros_like(got)
        for k in range(5):
            tr=roles(h,k)[0];use=p.index.isin(h.index[tr])&can
            for r in REAL:
                group=use&(remaining>LO[r]);a1=got[group,r].sum();a2=group.sum()
                v=(a1+1)/(a2+2);rate[p.fold==k,r]=v
                rates0.append(dict(context=context,fold=k,slot=r,n=a2,delivered=a1,rate=v))
        rate[remaining[:,None]<=LO[None,:]]=0.
        for i,o in enumerate(ids):
            a,_=curves[o];sel=prefixes[i];d=th.observed(a,sel,delay,True);e=p.at[o,'MWEBV']
            rules={'prefix':-1,**controls[i]};chosen={};details={}
            if context=='extra':
                for r in REAL:rules['slot'+str(r)]=slots[i][r]
            for seed in ([186,812] if context=='extra' else [186]):
                methods=['sed'] if seed==812 else ['information','availability','sed']
                if can[i] and remaining[i]>0:
                    gain,frac,pre,edges,after=forecast(g if seed==186 else g2,d,e,prior[i],90-remaining[i]-delay,remaining[i])
                    for r in range(9):
                        if remaining[i]<=LO[r]:continue
                        logs.append(dict(context=context,oid=o,seed=seed,slot=r,band='gri'[BAND[r]],start=LO[r],end=min(remaining[i],HI[r]),bits=gain[r],mass=frac[r],p=pre,
                                     rate=rate[i,r] if BAND[r]!=2 else np.nan,utility=gain[r]*rate[i,r] if BAND[r]!=2 else np.nan))
                for kind in methods:
                    name=kind if seed==186 else 'sed812'
                    r=request_index(gain,rate[i],kind) if can[i] and remaining[i]>0 else -1
                    chosen[name]=r;rules[name]=slots[i][r] if r>=0 else rules['first']
                    if r>=0:
                        details[name]=(gain[r],pre,edges[r],after[r])
            for name,j in rules.items():
                s=sel if j<0 else np.r_[sel,j]
                assert len(s)<=n+1 and (np.diff(s)>0).all()
                text=' '.join(map(str,s))
                if context=='extra' and name in ['first','same','opposite']:assert text==frozen['after_'+name][i],(o,text,name)
                success=receipt(a,j);sec=cost[o][s[1:]].sum()
                prior_p=new_p=info=np.nan
                if name in details:
                    info,prior_p,bins,pred=details[name]
                    if success:new_p=pred[np.searchsorted(bins,a[j,2])]
                schedule.append(dict(oid=o,context=context,policy=name,selected=text,ready=can[i],attempt=j>=0,success=success,slot=chosen.get(name,-1),
                             count=len(s)-1,seconds=sec,delay=delay,elapsed=a[s[-1],0]-a[0,0],wait=a[j,0]-a[sel[-1],0] if j>=0 else np.nan,
                             prior=prior_p,update=new_p,bits=info))
        print(context,'events at prefix',can.sum(),flush=True)
    table(schedule,'timing');table(logs,'gains');table(rates0,'delivery')
if __name__=='__main__':run()
