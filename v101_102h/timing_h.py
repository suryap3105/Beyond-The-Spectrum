"""Causal replay of the same recorded opportunities, with a six-attempt limit."""
from base_h import *
from functools import lru_cache
@lru_cache(maxsize=8192)
def has_pair(seq):
    a=np.asarray(seq)
    pairs=V.pairs(a,0.)
    valid=pairs[pairs[:,2]<=.25]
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

def observed(a,sel,delay,direct):
    b=a[sel]
    use=np.isfinite(b[:,2])
    if direct:use&=b[:,4]==0
    if delay:use&=(b[:,0]+delay<=a[0,0]+90)
    return b[use,:4]
def colors(d,e):
    p=V.pairs(d,e);q=p[p[:,2]<=.25]
    rep=lambda z:len(z)>1 and np.ptp(z[:,0])>=5
    return len(p)>0,rep(p),rep(q)
def run():
    lock();h,Y,sp,ref,s,curves,cost=parent_data();p=h[sp];n=len(p)
    rows=[];memo={};maps={}
    def schedule(oid,tag,key,delay=0,direct=False,budget=False):
        a,l=curves[oid];sec=cost[oid];sel,unknown=choose(a,sec,key,delay,budget)
        if key==GUARD and not delay and not budget:assert np.array_equal(sel,np.fromstring(s.at[oid,'selected'],dtype=int,sep=' '))
        assert sel[0]==0 and len(sel)<=7 and np.all(np.diff(sel)>0)
        d=observed(a,sel,delay,direct)
        ok=not unknown and B.usable(d)
        state=(oid,d.tobytes())
        if state not in memo:memo[state]=colors(d,p.at[oid,'MWEBV'])
        pair,rep,prec=memo[state]
        if ok:maps.setdefault(state,len(maps))
        seconds=sec[sel[1:]].sum()
        if budget:assert seconds<=180
        return dict(oid=oid,arm=tag,key=key,idx=maps[state] if ok else -1,spent=len(sel)-1,seconds=seconds if not unknown else np.nan,
             equal180=len(sel)==7 and np.all(sec[sel[1:]]==30),missing_cost=unknown or not np.isfinite(seconds),
             elapsed=a[sel[-1],0]-a[0,0],usable=ok,paired=pair,repeat=rep,precise=prec,measured=len(d),
             selected=' '.join(map(str,sel)))
    for key in POL:
        rows.extend(schedule(o,key,key) for o in p.index)
        print('Schedule',key,len(maps),flush=True)
    frame=pd.DataFrame(rows);sel=[];choice={}
    # Training-only safety constraint. Threshold-free objective, no test labels, calibration or cutoff examples.
    for k in range(5):
        tr=roles(h,k)[0];tr=h.index[tr[sp[tr]]]
        f=frame[frame.oid.isin(tr)].groupby('key').agg(support=('usable','sum'),precise=('precise','sum'),pairs=('paired','sum'),attempts=('spent','sum'))
        f['eligible']=(f.support>=f.at[GUARD,'support'])&(f.attempts<=f.at[GUARD,'attempts'])
        winner=f[f.eligible].sort_values(['precise','support','pairs','attempts'],ascending=[False,False,False,True],kind='stable').index[0]
        choice[k]=winner
        sel.extend(dict(fold=k,key=j,picked=j==winner,**r.to_dict()) for j,r in f.iterrows())
    table(sel,'choice');print('Winners',choice,flush=True)
    for name,delay,direct,budget in [('auto',0,False,False),('direct',0,True,False),('day1',1,False,False),('day3',3,False,False),('cap180',0,False,True)]:
        for pol in ([None] if name=='auto' else [GUARD,MAIN,None]):
            tag='auto' if name=='auto' else name+'_'+(pol or 'auto')
            rows.extend(schedule(o,tag,pol or choice[int(p.at[o,'fold'])],delay,direct,budget) for o in p.index)
    frame=table(rows,'visits')
    # Reuse exact histories when available, compute features once for every distinct changed observation set.
    data=np.zeros((len(maps),121),'f4');fold=np.zeros(len(maps),int)
    cache=np.load(F.C/'replay_inputs.npz');assert np.array_equal(cache['ids'][:n],p.index)
    raw=cache['x'][list(cache['modes']).index('guard'),:n]
    j=frame[frame.arm==GUARD].idx.to_numpy();same=set(j[j>=0])
    data[j[j>=0]]=raw[j>=0]
    for (o,b),i in maps.items():
        fold[i]=p.at[o,'fold']
        if i not in same:data[i]=G.vec(np.frombuffer(b,dtype=float).copy().reshape(-1,4),curves[o][1],p.at[o,'MWEBV'])[0]
        if i%1500==0:print('Distinct views',i,len(maps),flush=True)
    prob=np.zeros((len(maps),4))
    for k in range(5):
        model,_=F.frozen(data,k)
        z=np.load(R/f'v104c/results/forecasts/fold{k:02}.npz');cut=z['cutoffs'][z['keys'].tolist().index('conditional')]
        mask=fold==k;prob[mask]=decide(model(data[mask]),cut)
    out={}
    for key,f in frame.groupby('arm'):
        assert np.array_equal(f.oid,p.index)
        a=prob[f.idx].copy();a[f.idx<0]=[np.nan,np.nan,np.nan,-1];out[key]=a
    np.testing.assert_allclose(out[GUARD],ref[sp],equal_nan=True,atol=1.e-8)
    np.testing.assert_allclose(out[MAIN],np.load(F.P/'avoid_duplicate.npz')['v'],equal_nan=True,atol=1.e-8)
    old=np.load(F.C/'calls.npz')
    for key,arm in [('ordinary','ordinary'),('guard_direct','direct_'+GUARD),('guard180','cap180_'+GUARD)]:
        np.testing.assert_allclose(old['conditional'][list(old['modes']).index(key),:n],out[arm],equal_nan=True,atol=1.e-8)
    np.savez_compressed(D/'timing.npz',ids=p.index.to_numpy(str),**out)
    print('Reproduced guard, duplicate, ordinary, direct and 180s controls')
if __name__=='__main__':run()
