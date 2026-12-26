"""Build disjoint direct and packet-linked light curves. Simulate visit choices without scoring any E identity."""
from base_e import *
def histories():
    check('merged/photometry');q=read('merged/requests')
    tables={}
    for t in F.COLS:
        tables[t]=pd.concat([pd.read_csv(p,dtype={'pid':str,'candid':str,'parent_candid':str}) for p in sorted((S/'merged').glob('parents_'+t+'_*.gz'))],ignore_index=True)
        assert tables[t].mjd.lt(END).all() and set(tables[t].oid)<=set(q.index)
    t,d,f=V.catalogue(q,tables);limits=V.limits(tables,t)
    d={k:V.matrix(g) for k,g in d.groupby('oid')};f={k:g[['mjd','band','flux','err','packet']].to_numpy(float) for k,g in f.groupby('oid')}
    q['trigger']=t;q['usable']=[o in d and B.usable(d[o]) for o in q.index]
    q['quality']=[k in d and B.usable(d[k]) and K.V.qd(d[k]) for k in q.index]
    q['status']=np.select([q.trigger.isna(),q.trigger.lt(START),q.trigger.add(90).ge(END),~(q.trigger-q.discovery).between(-60,60),~q.usable,q.quality],
                         ['no_trigger','prior_trigger','censored','date_review','few_nights','well'],default='sparse')
    q['broker_receipt_utc']='';q['classification_receipt_utc']='';q['V11_eligible']=False
    raw={}
    for ty in ['detection','non_detection']:
        for oid,tbl in tables[ty].groupby('oid'):
            raw.setdefault(oid,[]).extend((r.mjd,r.fid-1,'failed' if ty=='detection' else 'limit',r.diffmaglim) for r in tbl.itertuples())
    a=q[q.status.isin(['sparse','well'])];streams={};visits=[];rows=[]
    for oid,b in a.iterrows():
        base=d[oid];assert abs(base[0,0]-b.trigger)<1e-6
        points=[[*r,0,'direct',np.nan] for r in base]
        def duplicate(t,c):return any(abs(t-r[0])<=2/86400 and c==r[1] for r in points)
        for tm,c,flux,sig,packet in f.get(oid,[]):
            if tm>b.trigger and not duplicate(tm,c):points.append([tm,c,flux,sig,1,'forced',packet])
        for tm,c,kind,depth in sorted(raw[oid]):
            if b.trigger<tm<=b.trigger+90 and not duplicate(tm,c):points.append([tm,c,np.nan,depth,0,kind,np.nan])
        points.sort(key=lambda r:r[0]);e=np.array([r[:5] for r in points],float)
        assert e[-1,0]<=b.trigger+90 and e[0,4]==0 and e[0,2]>0
        for i,r in enumerate(points):visits.append([oid,i,*r])
        streams[oid]=dict(direct=base,events=e,limits=limits.get(oid,np.empty((0,3))))
        for mode in ['ordinary','guard','ordinary_direct','guard_direct','full']:
            rec,z=Q.replay(e,np.full(len(e),np.nan),mode,b.MWEBV)
            assert rec['spent']<=6 or mode=='full'
            rows.append(dict(object_id=oid,**rec))
    output(q,'coverage')
    pd.DataFrame(visits,columns=['object_id','seq','mjd','band','flux','err_or_depth','forced','source','packet_mjd']).to_csv(R/'events.csv',index=False)
    joblib.dump(streams,R/'histories.joblib',compress=1)
    t=pd.DataFrame(rows);t.to_csv(R/'schedules.csv',index=False)
    assert not (t.query("mode=='ordinary'").usable.to_numpy()&~t.query("mode=='guard'").usable.to_numpy()).any()
    lock('histories',[R/'merged/photometry.json',R/'coverage.csv',R/'events.csv',R/'histories.joblib',R/'schedules.csv',P/'histories_e.py'])
    print(pd.crosstab(q.candidate_class,q.status),flush=True)
    print(a[a.candidate_class.eq('Ibc')][['parent','role','type','status']].to_string(),flush=True)
    print(t[t.object_id.isin(a.index[~a.quality])].groupby('mode')[['usable','repeat','precise_repeat','spent']].sum())
if __name__=='__main__':histories()
