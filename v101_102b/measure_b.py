"""Replay chronological acquisition on public measurements and censored exposures."""
from screen_b import *
import visits_a as V,features_a as G,joblib,depth_b
AR=A/'results'
POLS=['conditional','bridge']
MODES=['ordinary','single','one','repeat','spread']
def getdata():
    d=depth_b.retrieve(False)
    h=G.old_data()
    h=h.loc[~h.quality].copy()
    history=joblib.load(AR/'original.joblib')
    assert list(history)==list(h.index)
    raw=d['detection']
    x=raw[raw.rb.lt(.55)&raw.drb.ge(.95)&raw.isdiffpos.eq(1)&raw.dubious.eq(False)].copy()
    pos=np.linalg.norm(B.sky(x)-B.sky(h.reindex(x.oid)),axis=1)*206264.806
    x=x[pos<1.5].copy()
    x=V.between(x,h.trigger)
    x['original_rb']=x.rb
    # This separate sensitivity uses a different eligibility rule. Keep original scores in the receipt.
    x=x[x.magpsf.between(0,40,inclusive='neither')&x.sigmapsf.gt(0)].sort_values(['oid','mjd','pid']).drop_duplicates(['oid','fid','pid']).copy()
    x['flux']=10**(.4*(27.5-x.magpsf));x['err']=.4*np.log(10)*x.sigmapsf*x.flux;x['band']=x.fid-1
    x=x[x.flux>=5*x.err].copy()
    dt=x.groupby(['oid','fid']).mjd.diff()
    x=x[dt.isna()|dt.gt(2/86400)]
    by={k:v for k,v in x.groupby('oid')}
    s=V.between(d['non_detection'],h.trigger)
    s=s[s.diffmaglim.between(15,24)].copy()
    # Reject any known detection collision, including packets that fail current quality.
    times={k:np.sort(a.mjd.to_numpy()) for k,a in raw.groupby(['oid','fid'])}
    s=s.loc[[(u.oid,u.fid) not in times or np.min(abs(times[u.oid,u.fid]-u.mjd))>2/86400 for u in s.itertuples()]]
    s=s.sort_values(['oid','fid','mjd','diffmaglim']).drop_duplicates(['oid','fid','mjd'],keep='last')
    dt=s.groupby(['oid','fid']).mjd.diff()
    s=s[dt.isna()|dt.gt(2/86400)]
    limits={k:a for k,a in s.groupby('oid')}
    curves={};added=[];rows=[]
    for oid,w in history.items():
        full=w['full']
        extra=np.empty((0,4))
        if oid in by:
            t=by[oid]
            extra=V.unique(full,V.matrix(t))
            if len(extra):added.extend(t[t.mjd.isin(extra[:,0])].to_dict('records'))
        new=V.merge(full,extra)
        assert abs(new[0,0]-full[0,0])<1e-7 and B.usable(new)
        upper=np.empty((0,4))
        if oid in limits:
            a=limits[oid]
            upper=V.unique(new,np.column_stack((a.mjd,a.fid-1,np.full(len(a),np.nan),a.diffmaglim)))
        # Keep the alternative lower-RB exposures out of primary schedules.
        events=V.merge(full,upper)
        assert events[0,0]>=full[0,0]-1e-7 and events[-1,0]<=full[0,0]+90+1e-7
        assert np.isfinite(events[0,2])
        curves[oid]=dict(full=full,drb=new,events=events)
        ebv=h.at[oid,'MWEBV']
        def stats(v):
            p=V.pairs(v,ebv);return len(p),len(p)>=2 and np.ptp(p[:,0])>=5
        p,r=stats(full);q,u=stats(new)
        rows.append(dict(object_id=oid,limits=len(upper),n0=len(full),n1=len(new),new=len(extra),p0=p,p1=q,r0=r,r1=u))
    return h,curves,pd.DataFrame(rows),pd.DataFrame(added,columns=x.columns)
def plan(a,kind):
    # The decision to spend an opportunity uses time, band and previously observed flux only.
    start,base=a[0,:2];chosen=[0];anchors=[];attempted=[];last_night=int(start)
    if a[0,2]>=3*a[0,3]:anchors.append(start)
    for i,(t,b,flux,e) in enumerate(a[1:],1):
        if len(chosen)==7 or t>start+90:break
        if kind=='ordinary':use=True
        elif kind=='spread':use=int(t)>last_night
        elif b==base:use=True
        else:
            use=False
            if kind in ['one','repeat'] and anchors:
                # Attempt even if the companion will ultimately be undetected.
                same=int(anchors[-1])==int(t) and t-anchors[-1]<=.5
                if same and not attempted and t-start<=30:use=True
                if same and kind=='repeat' and len(attempted)==1 and t-attempted[0]>=5:use=True
                if use:attempted.append(t)
        if use:
            chosen.append(i);last_night=int(t)
            if b==base and flux>=3*e:anchors.append(t)
    return np.array(chosen,int),attempted
def summarize(oid,kind,a,idx,attempts,ebv):
    z=a[idx];v=z[np.isfinite(z[:,2])];p=V.pairs(v,ebv)
    return v,dict(object_id=oid,mode=kind,selected=' '.join(map(str,idx)),spent=len(idx)-1,measured=len(v),limits=len(z)-len(v),
        companions=len(attempts),attempt1=attempts[0]-v[0,0] if attempts else np.nan,attempt2=attempts[1]-v[0,0] if len(attempts)>1 else np.nan,
        pairs=len(p),repeat=len(p)>1 and np.ptp(p[:,0])>=5,usable=B.usable(v),end=z[-1,0]-z[0,0])
def run():
    h,curves,census,added=getdata()
    assert len(added)==census.new.sum()
    census.to_csv(R/'exposure.csv',index=False);added.to_csv(R/'quality_added.csv',index=False)
    joblib.dump(curves,R/'histories.joblib',compress=1)
    print('Censored visits and alternative detections',census.limits.sum(),len(added),'new repeats',sum(~census.r0&census.r1),flush=True)
    allh=F.history();loc=allh.index.get_indexer(h.index);assert (loc>=0).all()
    limits=joblib.load(U.U/'limits.joblib')
    base=U.read(AR/'features.npz')
    modes=MODES+['full','drb']
    features={m:(np.full((len(h),121),np.nan,'f4'),np.full((len(h),69),np.nan,'f4'),np.zeros(len(h),bool)) for m in modes}
    rows=[]
    for i,(oid,row) in enumerate(h.iterrows()):
        j=loc[i];o=curves[oid];a=o['events'];e=row.MWEBV
        assert base['ids'][j]==oid
        cache={o['full'].tobytes():(base['x'][2,j],base['z'][2,j])}
        for mode in modes:
            if mode in MODES:
                ix,at=plan(a,mode)
                v,record=summarize(oid,mode,a,ix,at,e);rows.append(record)
            else:v=o[mode]
            if not B.usable(v):continue
            key=v.tobytes()
            if key not in cache:cache[key]=G.vec(v,limits[j],e)
            features[mode][0][i],features[mode][1][i]=cache[key];features[mode][2][i]=True
        if i%300==0:print(i,'of',len(h),flush=True)
    pd.DataFrame(rows).to_csv(R/'schedules.csv',index=False)
    out={};inp={}
    for name,(x,z,ok) in features.items():
        inp['x_'+name]=x;inp['z_'+name]=z;inp['ok_'+name]=ok
        for pol in POLS:
            y=np.full((len(h),4),np.nan);y[:,3]=-1;out[pol+'__'+name]=y
    ids=h.index.to_numpy(str)
    U.write(R/'inputs.npz',ids=ids,**inp)
    for k in range(5):
        idx=[np.flatnonzero(features[m][2]&(h.fold.to_numpy()==k)) for m in modes]
        xx,zz=[np.vstack([features[m][i][j] for m,j in zip(modes,idx)]) for i in [0,1]]
        p=G.frozen(k,xx,zz)
        for pol,a in p.items():
            pos=0
            for m,j in zip(modes,idx):
                out[pol+'__'+m][j]=a[pos:pos+len(j)];pos+=len(j)
            assert pos==len(a)
    prev=U.read(AR/'heldout.npz')
    for pol in POLS:
        np.testing.assert_allclose(out[pol+'__full'],prev[pol+'__fixed_full'][loc],rtol=0,atol=1e-9)
    U.write(R/'schedule_calls.npz',ids=ids,**out)
    print('Predictions complete',flush=True)
if __name__=='__main__':run()
