"""Retrospective fixed-classifier comparison and reference replay."""
from policy_v import *
from timing_h import observed,colors
POLICIES=[GUARD,MAIN,'d1g3c0','eig','shortIb','pairedIb','guarded']+variants()+['t050','t051']
def run():
    lock();h,Y,sp,ref,s,curves,cost=parent_data();p=h[sp];n=len(p)
    rows=[];memo={};maps={};logs=[];early=early_models(h,Y);params=np.load(D/'params.npz');banks={k:Policy(k,params) for k in range(5)};prior=np.load(I/'channels.npz')
    clock=np.load(D/'time_params.npz');times={k:Policy(k,params,clock) for k in range(5)}
    def schedule(oid,tag,key,delay=0,direct=False,budget=False):
        a,l=curves[oid];sec=cost[oid];k=p.at[oid,'fold']
        if key in ('eig','shortIb','pairedIb'):
            if key=='pairedIb':bank=early[k]
            else:
                bank=old.Channel.__new__(old.Channel);bank.p=prior[f'{k}_p'];bank.rate=prior[f'{k}_rate']
                bank.q=prior[f'{k}_'+('base' if key=='eig' else 'shortIb')]
            sel,unknown=old.choose(a,sec,bank,'eig',delay,budget)
        elif key in (GUARD,MAIN,'d1g3c0'):sel,unknown=TH.choose(a,sec,key,delay,budget)
        else:
            log=[];sel,unknown=choose(a,sec,(times if key.startswith('t') else banks)[k],key,delay,budget,log)
            for i,reason,bits,best,pr,chan in log:
                # Only after decisions are finished are observed results joined for diagnostic scoring.
                mix=pr@chan;obs=yobs(a,i)
                actual=np.log2(chan[Y[h.index.get_loc(oid)],obs]/mix[obs]) if obs>=0 else 0.
                logs.append(dict(oid=oid,arm=tag,fold=k,offer=i,gap=a[i,0]-a[0,0],band=a[i,1],reason=reason,charged=i in sel,
                    expected=bits,best=best,actual=actual,prob_Ibc=pr[2]))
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
    for key in POLICIES:
        rows.extend(schedule(o,key,key) for o in p.index)
        print('Schedule',key,len(maps),flush=True)
    for name,delay,direct,budget in [('direct',0,True,False),('day1',1,False,False),('day3',3,False,False),('cap180',0,False,True)]:
        for pol in [MAIN,'guarded','m151','m050']:
            rows.extend(schedule(o,name+'_'+pol,pol,delay,direct,budget) for o in p.index)
    table(logs,'offers')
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
    before=np.load(I/'timing.npz')
    for tag in out:
        if tag in before.files:np.testing.assert_allclose(out[tag],before[tag],equal_nan=True,atol=1.e-8)
    if (D/'timing.npz').exists():
        with np.load(D/'timing.npz') as previous:
            for tag in previous.files:
                if tag!='ids':np.testing.assert_allclose(out[tag],previous[tag],atol=1e-8,equal_nan=True)
    np.savez_compressed(D/'timing.npz',ids=p.index.to_numpy(str),**out)
    print('Reference arms reproduced',len(out),len(maps),flush=True)
if __name__=='__main__':run()
