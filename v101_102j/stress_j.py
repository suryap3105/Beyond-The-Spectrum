"""Delayed visibility at each decision and separate measurement-drop controls on the paired arms."""
from model_j import *
from color_j import features
def choose(a,sec,method,delay):
    base,_=TH.choose(a,sec,MAIN,delay)
    for n in range(2,len(base)+1):
        q=a[base[:n]];q=q[(q[:,4]==0)&np.isfinite(q[:,2]),:4]
        if len(q)<2:continue
        c=V.pairs(q,0);c=c[(c[:,2]<=.25)&(c[:,0]<=30)]
        if len(c):break
    else:return base
    center=a[0,0]+c[0,0];known=a[base[n-1],0]+delay
    start=max(base[n-1]+1,int(np.searchsorted(a[:,0],known)))
    sel=list(base[base<start]);b=[]
    for j in range(start,len(a)):
        t,f=a[j,:2];gap=t-center
        if t-a[0,0]>90 or len(sel)>=7:break
        if gap<3:continue
        if gap<=5:
            if len(b)==2 or (len(b)==1 and (f==b[0])!=(method=='mono')):continue
            b.append(f)
        sel.append(j)
    return np.array(sel)
def run():
    lock();h,y,sp,ref,_,curves,cost=parent_data();p=h[sp];t=y[sp]
    a=csv('colors');main=a[a.arm=='H'].set_index('oid').loc[h.index]
    memo={};states=[];X=[];log=[];featuresets=[];owners=[]
    for env,delay in [('now',0),('day1',1),('day3',3),('direct',0)]:
        for method in ['mono','pair']:
            tag=env+'_'+method;states.append(tag);q=[]
            for o in p.index:
                a,l=curves[o];sec=cost[o];sel=choose(a,sec,method,delay)
                if not delay:assert np.array_equal(sel,alternative(a,sec,method))
                assert len(sel)<=7 and a[sel[-1],0]-a[0,0]<=90 and sel[0]==0
                d=TH.observed(a,sel,delay,env=='direct')
                key=(o,d.tobytes())
                if key not in memo:
                    c=features(d,h.at[o,'MWEBV'])
                    use=B.usable(d)
                    idx=len(X) if use else -1
                    if use:
                        X.append(G.vec(d,l,h.at[o,'MWEBV'])[0]);owners.append(p.at[o,'fold'])
                    memo[key]=idx,c
                idx,c=memo[key];q.append(c)
                log.append(dict(oid=o,tag=tag,idx=idx,equal180=len(sel)==7 and np.all(sec[sel[1:]]==30),attempts=len(sel)-1,exact=c['exact'],selected=' '.join(map(str,sel))))
            featuresets.append(pd.DataFrame(q))
    v=table(log,'stress_visits')
    allx=pd.concat([main,*featuresets],ignore_index=True);X=np.array(X,'f4');owners=np.array(owners)
    coef=csv('roles');coef=coef[coef['mode']=='B'].set_index('fold').coef
    forecast=np.empty((len(X),4))
    for k in range(5):
        tr=roles(h,k)[0];model,_=F.frozen(X,k)
        s=np.column_stack([expert(allx,tr,y,c,'B') for c in [0,1]])[len(h):]
        values=np.zeros((len(X),2));r=v.idx.to_numpy();values[r[r>=0]]=s[r>=0]
        use=owners==k;prob=model(X[use]);cut=np.load(D/'frozen.npz')['cut'+str(k)]
        logits=np.log(prob.clip(1e-12));logits[:,:2]-=coef[k]*values[use]
        forecast[use]=decide(softmax(logits,axis=1) if coef[k] else prob,cut)
    results=[];pred={};delta=[];old=np.load(D/'pred.npz')
    for env in ['now','day1','day3','direct']:
        fixed=np.ones(len(p),bool)
        for name in ['pair','mono']:
            key=env+'_'+name;g=v[v.tag==key];ix=g.idx.to_numpy()
            a=forecast[ix].copy();a[ix<0]=[np.nan]*3+[-1]
            pred[key]=a
            fixed&=g.equal180.to_numpy()
            if env=='now':np.testing.assert_allclose(a,old[name+'__B'],atol=1.e-8,equal_nan=True)
            results.append(dict(env=env,method=name,exact=sum(g.exact),exact_Ibc=sum(g.exact.to_numpy()&(t==2)),**metrics(t,a)))
        for subset,mask in [('all',np.ones(len(t),bool)),('equal',fixed)]:
            wt=weights(t[mask]);scores=[distribution(t[mask],pred[env+'_'+n][mask],wt) for n in ['pair','mono']]
            diff=scores[0]-scores[1];lo,hi=np.quantile(diff[1:,0],[.025,.975])
            delta.append(dict(env=env,subset=subset,n=sum(mask),delta=diff[0,0],lo=lo,hi=hi))
    np.savez_compressed(D/'stress_pred.npz',ids=p.index.to_numpy(str),**pred)
    print(table(results,'stress')[['env','method','exact','exact_Ibc','TP','FP','AP']])
    print(table(delta,'stress_effects'))
if __name__=='__main__':run()
