"""Freeze chronological direct attempts. No future flux enters visit selection."""
from base_m import *
from base_h import parent_data
import timing_h as th
def schedules(a,sec):
    # H is chronological and ignores delayed points in the choice of visits.
    r=th.choose(a,sec,MAIN)[0];t=a[:,0]-a[0,0]
    arms={'H':r,'direct':r}
    for days in (14,30):
        x=r[t[r]<=days]
        for n in (3,4,5,7):arms[f'd{days}_{n}']=x[:n]
    def extra(first,name,end):
        if name=='after' and len(first)<7 or name=='early' and len(first)<3:return {name+'_'+key:first for key in ('first','opposite','same')}
        out={};last=first[-1];anchor=a[last,1]
        for key in ('first','opposite','same'):
            new=first
            for u in range(last+1,len(a)):
                if t[u]>end:break
                if key=='opposite' and a[u,1]==anchor:continue
                if key=='same' and a[u,1]!=anchor:continue
                new=np.r_[first,u];break
            out[name+'_'+key]=new
        return out
    arms.update(extra(r,'after',90));arms.update(extra(arms['d14_3'],'early',14))
    # Chronological ceiling using every recorded direct point up to the deadline.
    for days in (14,30,90):arms['all'+str(days)]=np.flatnonzero(t<=days)
    return arms
def run():
    lock();h,y,sp,ref,_,curves,cost=parent_data();p=h[sp];m=len(p);rows=[];views=[];plain=[];maps={};features=[];limits=[];owners=[]
    for i,o in enumerate(p.index):
        a,l=curves[o];e=p.at[o,'MWEBV'];sec=cost[o]
        if not i:print('limits',l.shape,l[:2],flush=True)
        if len(l):limits.extend(np.asarray(l)[:,0].tolist())
        arms=schedules(a,sec)
        for tag,sel in arms.items():
            assert sel[0]==0 and np.all(np.diff(sel)>0)
            q=a[sel];mask=np.isfinite(q[:,2])
            if tag!='H':mask&=q[:,4]==0
            d=q[mask,:4];state=(o,d.tobytes())
            if state not in maps:
                maps[state]=len(plain);plain.append(d);owners.append(o)
                # Preserve original discovery limits, never join later non-detections.
                X=G.vec(d,l,e)[0] if B.usable(d) else np.full(121,np.nan,'f')
                features.append(X)
            c=V.pairs(d,e);j0=maps[state]
            rows.append(dict(oid=o,arm=tag,idx=j0,selected=' '.join(map(str,sel)),attempts=len(sel),seconds=sec[sel[1:]].sum(),elapsed=q[-1,0]-q[0,0],measured=len(d),usable=B.usable(d),g=sum(d[:,1]==0),r=sum(d[:,1]==1),nights=len(np.unique(np.floor(d[:,0]))),pair=len(c)>0,precise=sum(c[:,2]<=.25),rate=len(c)>=2 and np.ptp(c[:,0])>=3))
        if i%250==0:print('events',i,'histories',len(plain),flush=True)
    t=table(rows,'visits')
    print('limit range',min(limits,default=None),max(limits,default=None))
    X=np.array(features,dtype='f');ok=np.isfinite(X).any(1);assert np.array_equal(ok[t.idx],t.usable)
    joblib.dump((owners,plain),D/'histories.joblib',compress=1)
    store={};out={};prior=np.load(L/'pred.npz')
    for k in range(5):
        model,_=F.frozen(X[ok],k);prob=np.full((len(X),3),np.nan)
        prob[ok]=model(X[ok]);store['p'+str(k)]=prob
        test=p.fold.to_numpy()==k;cut=np.load(J/'frozen.npz')['cut'+str(k)]
        for name,g in t.groupby('arm'):
            assert np.array_equal(p.index,g.oid)
            ids=g.idx.to_numpy();sel=test&ok[ids]
            record(out,name,m,sel,decide(prob[ids[sel]],cut))
    for tag in ['H','direct']:np.testing.assert_allclose(out[tag],prior[tag+'__control'],equal_nan=True,atol=2e-8)
    np.savez_compressed(D/'scores.npz',owners=np.array(owners),**store)
    np.savez_compressed(D/'pred.npz',ids=p.index.to_numpy(str),**out)
    print(t.groupby('arm')[['usable','pair','measured','precise']].sum(),flush=True)
if __name__=='__main__':run()
