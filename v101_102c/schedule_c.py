"""Historical policies. Actions use only date, filter and earlier requested detections."""
from registry_c import *
POLS=['conditional','bridge']
MAIN=['ordinary','reserve','adaptive']
MODES=['full',*MAIN,'single','gap3','gap7','gap10','complement','ordinary_direct','reserve_direct','adaptive_direct','ordinary30','adaptive30','ordinary_packet','adaptive_packet','ordinary180','reserve180','adaptive180','single180','guard','guard_direct','guard180']
def choose(a,sec,mode):
    horizon=30 if mode.endswith('30') and not mode.endswith('180') else 90
    budget=mode.endswith('180');allobs=mode=='full'
    name=mode.replace('_direct','').removesuffix('180').removesuffix('30')
    gap={'gap3':3,'gap7':7,'gap10':10}.get(name,5)
    trigger=a[0,0];anchor=np.nan;unc=np.nan;ix=[0];cost=0.;known=True
    observed=[a[0,:4]];skipped=0;unknown=-1
    for i in range(1,len(a)):
        t,b=a[i,:2]
        if (not allobs and len(ix)==7) or t-trigger>horizon or (budget and cost>=180):break
        if name=='single' and b!=a[0,1]:continue
        if t-anchor<gap and (name!='guard' or B.usable(np.asarray(observed))):
            skipped+=1;continue
        if name=='complement' and any(np.floor(r[0])==np.floor(t) and r[1]==b and r[2]>=3*r[3] for r in observed):continue
        if not np.isfinite(sec[i]):
            known=False
            if budget:unknown=i;break
        elif budget and cost+sec[i]>180:continue
        ix.append(i);cost+=sec[i]
        # Visibility is determined only after the visit is spent. No forced flux is shown.
        if not a[i,4] and np.isfinite(a[i,2]):
            observed.append(a[i,:4])
            if name not in ('single','ordinary','full') and np.isnan(anchor) and t-trigger<=30:
                p=V.pairs(np.array(observed),0.)
                if name!='reserve':p=p[p[:,2]<=.25]
                if len(p):anchor=trigger+p[0,0];unc=p[0,2]
    return np.array(ix),known,cost if known else np.nan,anchor-trigger,unc,skipped,unknown
def replay(a,sec,mode,ebv):
    avail=np.flatnonzero(a[:,4]==0) if mode.endswith('_packet') else np.arange(len(a))
    ix,known,cost,when,unc,skipped,unknown=choose(a[avail],sec[avail],mode.removesuffix('_packet'))
    ix=avail[ix]
    z=a[ix];flux=np.isfinite(z[:,2])
    omit=mode.endswith('_direct') or mode.endswith('30')
    vis=flux&(z[:,4]==0) if omit else flux
    v=z[vis,:4];assert len(v) and v[0,0]==a[0,0]
    p=V.pairs(v,ebv);q=p[p[:,2]<=.25]
    def repeat(p):return len(p)>1 and np.ptp(p[:,0])>=5
    ok=unknown<0
    row=dict(mode=mode,selected=' '.join(map(str,ix)),spent=len(ix)-1,seconds=cost,known=known,unknown_at=unknown,scorable=ok,
         six30=len(ix)==7 and np.all(sec[ix[1:]]==30),elapsed=z[-1,0]-z[0,0],anchor=when,unc=unc,skips=skipped,
         censored=sum(~flux),forced=sum(z[:,4]),measured=len(v),usable=ok and B.usable(v),both=len(np.unique(v[:,1]))==2,
         paired=len(p)>0,pairs=len(p),repeat=repeat(p),precise_repeat=repeat(q),precise=len(q),first=p[0,0] if len(p) else np.nan,
         color_change=p[-1,1]-p[0,1] if repeat(p) else np.nan,color_sigma=np.hypot(p[-1,2],p[0,2]) if repeat(p) else np.nan)
    return row,v
def run():
    streams=joblib.load(R/'streams.joblib');h=df(R/'streams.csv')
    q=df(OLD/'sparse.csv');t=U.read(OLD/'frozen_new.npz')
    assert np.array_equal(q.index,t['ids'])
    h.loc[q.index,'fold']=t['assignment']
    h.loc[df(R/'holds.csv').index,'fold']=-1
    e=pd.read_csv(R/'timed_events.csv',float_precision='round_trip')
    seconds={k:g.cost.to_numpy() for k,g in e.groupby('object_id')}
    assert not e.duplicate.any()
    rows=[];l=len(h);shape=(len(MODES),l)
    x=np.full((*shape,121),np.nan,'f4');z=np.full((*shape,69),np.nan,'f4')
    for j,(oid,o) in enumerate(h.iterrows()):
        a,lim=streams[oid];sec=seconds[oid];assert len(sec)==len(a)
        cache={}
        for i,m in enumerate(MODES):
            rec,v=replay(a,sec,m,o.MWEBV);rows.append(dict(object_id=oid,**rec))
            if o.fold<0 or not rec['usable']:continue
            key=v.tobytes()
            if key not in cache:cache[key]=G.vec(v,lim,o.MWEBV)
            x[i,j],z[i,j]=cache[key]
        if j%400==399:print('Replayed',j+1,flush=True)
    records=pd.DataFrame(rows);records.to_csv(R/'schedules.csv',index=False)
    mask=records.usable.to_numpy().reshape(l,-1).T
    f=h.fold.to_numpy(int)
    calls={p:np.tile([np.nan,np.nan,np.nan,-1.],(*shape,1)) for p in POLS}
    for k in range(5):
        j=mask&(f[None,:]==k)
        for p,y in G.frozen(k,x[j],z[j]).items():calls[p][j]=y
    ids=h.index.to_numpy(str)
    if (R/'calls.npz').exists():
        old=U.read(R/'calls.npz')
        assert np.array_equal(old['ids'],ids)
        for p in POLS:
            for i,m in enumerate(old['modes']):
                np.testing.assert_allclose(old[p][i],calls[p][MODES.index(m)],atol=1e-10,rtol=0,equal_nan=True)
    U.write(R/'replay_inputs.npz',ids=ids,modes=MODES,x=x,z=z,fold=f)
    U.write(R/'calls.npz',ids=ids,modes=MODES,fold=f,**calls)
    print(records[records.object_id.isin(h.index[:1493])].groupby('mode')[['spent','usable','paired','repeat','precise_repeat','known','six30']].sum().to_string())
if __name__=='__main__':run()
