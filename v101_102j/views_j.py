"""Freeze observation sequences before extracting colors. No outcomes in allocation."""
from base_j import *
ARMS=['H','pair','mono','day1','day3','direct','noise','thin_g','thin_r','packet']
def packets(h):
    src=R/'v101_102a/sources'
    frames={t:pd.concat([pd.read_csv(p,dtype={'pid':str,'candid':str,'parent_candid':str}) for p in sorted(src.glob('sparse_'+t+'_*.csv.gz'))]) for t in ['detection','forced_photometry']}
    tr,d,f=E.V.catalogue(h,frames,True)
    table(f[['oid','parent_candid','mjd','band','packet','flux','err']],'packet_links')
    return {(r.oid,int(r.band),round(r.mjd,6)):r.packet for r in f.itertuples()}
def alternative(a,sec,key):
    # Copy H up to the first usable direct pair. Competing plans differ only at follow-up.
    ix,_=TH.choose(a,sec,MAIN)
    for n in range(2,len(ix)+1):
        first=ix[:n];q=a[first];q=q[(q[:,4]==0)&np.isfinite(q[:,2]),:4]
        if len(q)<2:continue
        c=V.pairs(q,0.);c=c[(c[:,2]<=.25)&(c[:,0]<=30)]
        if len(c):break
    else:return ix
    center=a[0,0]+c[0,0];sel=list(first);b=None
    for j in range(first[-1]+1,len(a)):
        t,f=a[j,:2];gap=t-center
        if t-a[0,0]>90 or len(sel)>=7:break
        if gap<3:continue
        if gap<=5:
            if b==-1.:continue
            if b is None:b=f
            elif (f==b)!=(key=='mono'):continue
            else:b=-1.
        sel.append(j)
    return np.array(sel)
def run():
    lock();h,Y,sp,ref,s,curves,cost=parent_data()
    p=h[sp];links=packets(p);rng=np.random.default_rng(1812)
    obs={};rows=[];maps={};views=[];owners=[]
    for oid in p.index:
        a,lim=curves[oid];sec=cost[oid];obs[oid]={}
        for key in ARMS:
            delay={'day1':1,'day3':3}.get(key,0)
            sel=alternative(a,sec,key) if key in ('pair','mono') else TH.choose(a,sec,MAIN,delay)[0]
            assert len(sel)<=7 and sel[0]==0 and np.all(np.diff(sel)>0) and a[sel[-1],0]-a[0,0]<=90
            d=TH.observed(a,sel,delay,key=='direct').copy()
            nlink=nmiss=0
            if key=='packet':
                idx=sel[np.isfinite(a[sel,2])]
                ts=[links.get((oid,int(a[j,1]),round(a[j,0],6)),np.inf) if a[j,4] else a[j,0] for j in idx]
                nmiss=sum(~np.isfinite(ts));nlink=int(a[idx,4].sum())-nmiss
                d=d[np.array(ts)<=a[0,0]+90]
            if key=='noise':
                # Extra depth-dependent sky + photon variance, anchored to empirical errors.
                sig=np.hypot(.75*d[:,3],.02*np.abs(d[:,2]))
                d[1:,2]+=rng.normal(size=len(d)-1)*sig[1:];d[1:,3]=np.hypot(d[1:,3],sig[1:])
            if key.startswith('thin'):
                keep=(d[:,1]!=int(key[-1]=='r'))|(rng.random(len(d))>=.5);keep[0]=True;d=d[keep]
            obs[oid][key]=d;state=(oid,d.tobytes())
            usable=B.usable(d)
            if usable and state not in maps:
                maps[state]=len(views);views.append(d);owners.append(oid)
            rows.append(dict(oid=oid,arm=key,idx=maps[state] if usable else -1,spent=len(sel)-1,seconds=sec[sel[1:]].sum(),equal180=len(sel)==7 and np.all(sec[sel[1:]]==30),elapsed=a[sel[-1],0]-a[0,0],measured=len(d),linked=nlink,missing=nmiss,selected=' '.join(map(str,sel))))
    r=table(rows,'visits')
    print('views',len(views),r.groupby('arm')[['spent','equal180','linked','missing']].sum(),flush=True)
    ds=joblib.load(R/'v102s/results/curves.joblib')[:len(h)]
    print('dense',type(ds),ds[0].shape,ds[0][0],flush=True)
    assert all(abs(d[0,0]-t)<.0001 for d,t in zip(ds,h.trigger))
    for oid,d in zip(h.index,ds):
        if oid not in obs:
            a=np.c_[d,np.zeros(len(d))];sel=TH.choose(a,np.ones(len(d))*30,MAIN)[0]
            obs[oid]={'H':d[sel],'dense':d}
    joblib.dump(obs,D/'views.joblib',compress=2)
    X=np.empty((len(views),121),'f4')
    for j,(o,d) in enumerate(zip(owners,views)):
        X[j]=G.vec(d,curves[o][1],p.at[o,'MWEBV'])[0]
    store={}
    for k in range(5):
        pred,_=F.frozen(X,k);z=np.load(R/f'v104c/results/forecasts/fold{k:02}.npz')
        cut=z['cutoffs'][z['keys'].tolist().index('conditional')]
        store['p'+str(k)]=pred(X);store['cut'+str(k)]=cut
    old=np.load(I/'timing.npz');assert np.array_equal(old['ids'],p.index)
    for key in ['H','day1','day3','direct']:
        idx=r[r.arm==key].idx.to_numpy();a=np.tile([np.nan]*3+[-1],(len(p),1))
        for k in range(5):
            use=(idx>=0)&(p.fold.to_numpy()==k)
            a[use]=decide(store['p'+str(k)][idx[use]],store['cut'+str(k)])
        np.testing.assert_allclose(a,old[MAIN if key=='H' else key+'_'+MAIN],equal_nan=True,atol=1.e-8)
    np.savez_compressed(D/'frozen.npz',ids=p.index.to_numpy(str),**store)
    print('Verified four baselines')
if __name__=='__main__':run()
