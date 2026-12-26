"""Fixed forms for all arms. Score calibration uses the convex inverse-temperature loss."""
from base105 import *
from numba import njit
import math
METRICS=["enrolled","Ibc","supported","supported_Ibc","TP","FP","recall","precision_083","AP","macro_F1","loss","balanced","FPR","low","brier","ECE","coverage","abstained_Ibc","risk"]
SUB=["original","dated","new","matched","sparse","extra","original_matched","original_sparse"]
def masks(h,v):
    o=h.original.values[v]
    old=h.prior_support.values[v]
    q=h.Q_D.values[v]
    return np.stack([o,np.ones(len(v),bool),~o,old,~q,~old,o&old,o&~q])
@njit(cache=True)
def ratio(a,b):return a/b if b>0 else np.nan
@njit(cache=True)
def temp(p,y,include):
    # Derivative of negative log likelihood wrt inverse temperature, bounded to T in [0.4,5].
    logs=np.log(np.maximum(p[include],1.e-12))
    t=y[include]
    lo=.2;hi=2.5
    for _ in range(24):
        w=(lo+hi)*.5
        total=0.
        for i in range(len(t)):
            s=z=0.
            for j in range(logs.shape[1]):
                v=np.exp(w*logs[i,j])
                z+=v
                s+=v*logs[i,j]
            total+=s/z-logs[i,t[i]]
        if total<0:lo=w
        else:hi=w
    return (lo+hi)*.5
@njit(cache=True)
def binary(a):
    out=np.empty((len(a),2))
    out[:,0]=1-a;out[:,1]=a
    return out
@njit(cache=True)
def power(a,w):
    if w==1.:return a
    p=max(a,1.e-12)**w
    return p/(p+max(1-a,1.e-12)**w)
@njit(cache=True)
def factors(row,arch):
    if arch==3:
        z=row[0]+row[1]
        return row[5],row[1]/z if z>0 else .5
    if arch==0:
        z=row[1]+row[2]
        return z,row[2]/z if z>0 else .5
    return row[3],row[4]
@njit(cache=True)
def predict(raw,arch,cal,pars):
    p=np.empty((len(raw),3))
    for i in range(len(raw)):
        if arch==0 and cal<2:
            p[i,:]=raw[i,:3]
        else:
            a,b=factors(raw[i],arch)
            if cal==2:
                a=power(a,pars[0]);b=power(b,pars[1])
            if arch==3:
                p[i,0]=(1-a)*(1-b);p[i,1]=(1-a)*b;p[i,2]=a
            else:
                p[i,0]=1-a;p[i,1]=a*(1-b);p[i,2]=a*b
        if cal==1:
            total=0.
            for j in range(3):
                p[i,j]=max(1.e-12,p[i,j])**pars[0]
                total+=p[i,j]
            for j in range(3):p[i,j]/=total
    return p
@njit(cache=True)
def fitcal(raw,y,use,arch,cal):
    w=np.ones(2)
    if cal==1:
        w[0]=temp(predict(raw,arch,0,w),y,use)
    if cal==2:
        a=np.empty(len(y));b=a.copy()
        for i in range(len(y)):a[i],b[i]=factors(raw[i],arch)
        if arch==3:
            w[0]=temp(binary(a),(y==2).astype(np.int64),use)
            w[1]=temp(binary(b),(y==1).astype(np.int64),use&(y!=2))
        else:
            w[0]=temp(binary(a),(y!=0).astype(np.int64),use)
            w[1]=temp(binary(b),(y==2).astype(np.int64),use&(y!=0))
    return w
@njit(cache=True)
def rank(p,arch):
    if arch!=2:return p[2]
    z=p[1]+p[2]
    return p[2]/z if z>=.5 else -1.
@njit(cache=True)
def best(y,s,use):
    t=y[use];v=s[use]
    ids=np.argsort(-v)
    npos=(t==2).sum();nneg=len(t)-npos
    tp=fp=record=0
    cut=1.0000000000000002
    if not npos or not nneg:return cut
    for j,i in enumerate(ids):
        if v[i]<0:break
        if t[i]==2:tp+=1
        else:fp+=1
        if fp/nneg>.02:break
        if j+1<len(ids) and v[ids[j+1]]==v[i]:continue
        if tp>record and .083*(tp/npos)>=.70*(.083*(tp/npos)+.917*(fp/nneg)):
            cut=v[i];record=tp
    return cut
@njit(cache=True)
def fitcut(p,y,q,use,arch):
    s=np.empty(len(p))
    for i in range(len(p)):s[i]=rank(p[i],arch)
    cuts=np.full((2,2),best(y,s,use))
    back=np.zeros(2,np.bool_)
    for g in range(2):
        j=use&(q==g)
        n=(y[j]==2).sum()
        if n>=10 and j.sum()-n>=100:cuts[1,g]=best(y,s,j)
        else:back[g]=True
    return cuts,back
@njit(cache=True)
def decide(p,q,arch,cuts,retain):
    d=np.empty(len(p),np.int8)
    for i in range(len(p)):
        a,b,c=p[i]
        margin=2*max(a,b,c)+min(a,b,c)-1.
        if retain==1 and -(a*np.log(max(a,1.e-12))+b*np.log(max(b,1.e-12))+c*np.log(max(c,1.e-12)))>.8*np.log(3.):
            d[i]=-1
        elif retain==2 and margin<.10:d[i]=-1
        elif rank(p[i],arch)>=cuts[int(q[i])]:d[i]=2
        elif arch==2:d[i]=int(b+c>=.5)
        else:d[i]=int(b>a)
    return d
@njit(cache=True)
def summary(y,p,d,order,use):
    actual=np.zeros(3);calls=np.zeros(3);hit=np.zeros(3)
    n=np.zeros(3);loss=np.zeros(3);bias=np.zeros(10)
    brier=0.
    for i in range(len(y)):
        if not use[i]:continue
        a=y[i];actual[a]+=1
        if d[i]<0:continue
        n[a]+=1;calls[d[i]]+=1;hit[a]+=d[i]==a
        loss[a]-=np.log(max(p[i,a],1.e-12))
        err=p[i,2]-(1. if a==2 else 0.)
        brier+=err*err
        bias[min(9,int(p[i,2]*10))]+=err
    alln=actual.sum();valid=n.sum()
    ap=low=0.
    if n[2]>0 and valid>n[2]:
        tp=fp=last=0
        for j,i in enumerate(order):
            if use[i] and d[i]>=0:
                if y[i]==2:tp+=1
                else:fp+=1
            if j+1<len(order) and p[order[j+1],2]==p[i,2]:continue
            if tp>last:
                ap+=(tp-last)*tp/(tp+fp)
                if fp/(valid-n[2])<=.02:low=tp/n[2]
                last=tp
        ap/=n[2]
    else:ap=low=np.nan
    tp=hit[2];fp=calls[2]-tp
    rec=ratio(tp,actual[2]);rate=ratio(fp,alln-actual[2])
    std=ratio(.083*rec,.083*rec+.917*rate)
    mac=bal=0.
    for i in range(3):
        mac+=ratio(2*hit[i],actual[i]+calls[i])/3
        bal+=ratio(loss[i],n[i])/3
    return np.array([alln,actual[2],valid,n[2],tp,fp,rec,std,ap,mac,ratio(loss.sum(),valid),bal,rate,low,
                   ratio(brier,valid),ratio(np.abs(bias).sum(),valid),ratio(valid,alln),actual[2]-n[2],ratio(valid-hit.sum(),valid)])
@njit(cache=True)
def grid(raw,y,q,o,nc,nt,ns,group):
    # First two roles are calibration and threshold, ns are reserved before this target.
    start=nc+nt+ns;stop=start+group.shape[1]
    r=np.empty((144,len(group),19))
    pars=np.empty((144,6))
    count=0
    for arch in range(4):
        for cal in range(3):
            for source in range(2):
                keep=o if source else np.ones(len(y),np.bool_)
                w=fitcal(raw[:nc],y[:nc],keep[:nc],arch,cal)
                pt=predict(raw[nc:nc+nt],arch,cal,w)
                cuts,back=fitcut(pt,y[nc:nc+nt],q[nc:nc+nt],keep[nc:nc+nt],arch)
                p=predict(raw[start:stop],arch,cal,w)
                order=np.argsort(-p[:,2])
                for rule in range(2):
                    for retain in range(3):
                        d=decide(p,q[start:stop],arch,cuts[rule],retain)
                        for g in range(len(group)):
                            r[count,g]=summary(y[start:stop],p,d,order,group[g])
                        pars[count,0:2]=w
                        pars[count,2:4]=cuts[rule]
                        pars[count,4]=back[0] and rule==1;pars[count,5]=back[1] and rule==1
                        count+=1
    return r,pars
def evaluate_bank(bank,h,y,v,sizes,target):
    nc,nt,nsel,neval=sizes
    skip=nsel if target=="test" else 0
    take=neval if target=="test" else nsel
    group=masks(h,v[nc+nt+skip:nc+nt+skip+take])
    met=[];pars=[]
    for fam,pop,route in product(range(2),range(3),range(2)):
        r,w=grid(bank[fam,pop,route],y[v],h.Q_D.values[v],h.original.values[v],nc,nt,skip,group)
        met.append(r);pars.append(w)
    return np.concatenate(met),np.concatenate(pars)
def apply(bank,idx,params,q):
    a,b,r,arch,cal,source,rule,retain=POL[idx]
    p=predict(bank[a,b,r],arch,cal,params[:2])
    d=decide(p,q,arch,params[2:4],retain)
    p[d<0]=np.nan
    return p,d
