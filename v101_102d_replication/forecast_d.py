"""Keep the C functions unchanged and hash all 2025 forecasts before reading type evidence."""
from common_d import *
def run():
    check('enrollment');check('linkage');check('photometry')
    h=dload('observations');streams=joblib.load(R/'streams.joblib')
    assert list(h.index)==list(streams) and h.index.is_unique and h.parent.is_unique
    assert not h.prior.any() and not h.V11_eligible.any()
    assert all(h.fold==[int(digest('fold',p)[:10],16)%5 for p in h.parent])
    e=pd.read_csv(R/'timed_events.csv',float_precision='round_trip')
    seconds={k:g.cost.to_numpy() for k,g in e.groupby('object_id')}
    assert not e.duplicate.any()
    rows=[];l=len(h);shape=(len(MODES),l)
    x=np.full((*shape,121),np.nan,'f4');z=np.full((*shape,69),np.nan,'f4')
    for j,(oid,o) in enumerate(h.iterrows()):
        a,lim=streams[oid];sec=seconds[oid];assert len(sec)==len(a)
        cache={}
        for i,m in enumerate(MODES):
            rec,v=Q.replay(a,sec,m,o.MWEBV);rows.append(dict(object_id=oid,**rec))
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
    U.write(R/'features.npz',ids=ids,modes=MODES,x=x,z=z,fold=f)
    U.write(R/'calls.npz',ids=ids,modes=MODES,fold=f,**calls)
    inputs=[P/n for n in ['streams_d.py','times_d.py','forecast_d.py','archive_d.py']]
    lock('predictions',inputs+[R/fn for fn in ['enrollment.json','linkage.json','photometry.json','observations.csv','disposition.csv','events.csv','timed_events.csv','streams.joblib','features.npz','calls.npz','schedules.csv']])
    print('Frozen',len(h),'parents',len(records),'replays',flush=True)
    print(records[records.object_id.isin(h.index[h.status=='sparse'])].groupby('mode')[['spent','repeat','usable','known','six30']].sum().to_string(),flush=True)
if __name__=='__main__':run()
