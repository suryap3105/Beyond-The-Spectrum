"""Source snapshot from v102c/measure_c.py and v101_102h/timing_h.py.
Isolate the original scheduling functions from legacy training import side effects.
Validated against the recorded choices for every sparse parent.
"""
import numpy as np
MAIN='d1g5c0'
def pairs(d,ebv):
    z=d[d[:,2]>=3*d[:,3]]
    days=np.floor(z[:,0])
    out=[]
    for date in np.unique(days):
        v=z[days==date]
        if len(v)<2 or np.ptp(v[:,1])==0:continue
        stats=[]
        for band in (0,1):
            t,b,f,e=v[v[:,1]==band].T
            w=e**-2
            flux=w@f/w.sum()
            stats.append([w@t/w.sum(),27.5-2.5*np.log10(flux)-[3.30,2.29][band]*ebv,(2.5/np.log(10))**2/(w.sum()*flux**2)])
        (tg,g,eg),(tr,r,er)=stats
        if abs(tg-tr)<=.5:out.append([.5*(tg+tr)-d[0,0],g-r,np.sqrt(eg+er),date,tg-tr])
    return np.array(out,float).reshape(-1,5)
from functools import lru_cache
@lru_cache(maxsize=8192)
def has_pair(seq):
    a=np.asarray(seq)
    candidate=pairs(a,0.)
    valid=candidate[candidate[:,2]<=.25]
    return a[0,0]+valid[0,0] if len(valid) else np.nan
def choose(a,sec,key,delay=0,budget=False):
    ordinary=key=='ordinary'
    dup,gap,alt=(0,0,0) if ordinary else (int(key[1]),int(key[3:-2]),int(key[-1]))
    t0=a[0,0];sel=[0];seen=[tuple(a[0,:4])];started={(int(t0),a[0,1])}
    delivered={int(t0)};pending=[];anchor=np.nan;spent=0.;unknown=False
    for i in range(1,len(a)):
        t,b=a[i,:2]
        if t-t0>90 or len(sel)>=7 or (budget and spent>=180):break
        while pending and pending[0][0]<=t:
            _,pt=pending.pop(0)
            seen.append(pt)
            if pt[2]>=3*pt[3]:delivered.add(int(pt[0]))
            if not ordinary and np.isnan(anchor) and pt[0]-t0<=30:anchor=has_pair(tuple(seen))
        two=len(delivered)>=2
        if dup and not two and (int(t),b) in started:continue
        if two and t-anchor<gap:continue
        # After adequate support, wait up to three days for the opposite band following a direct detection.
        if alt and two and seen[-1][1]==b and seen[-1][2]>=3*seen[-1][3] and t-seen[-1][0]<3:continue
        if budget:
            if not np.isfinite(sec[i]):unknown=True;break
            if spent+sec[i]>180:continue
            spent+=sec[i]
        sel.append(i);started.add((int(t),b))
        if not a[i,4] and np.isfinite(a[i,2]):pending.append((t+delay,tuple(a[i,:4])))
    return np.array(sel),unknown
