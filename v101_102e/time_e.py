"""Exposure-matched sensitivity check. Actual integration metadata only."""
from fetch_e import *
def exposures(live):
    url='https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci'
    def job(a):
        b=min(a+40,61375)
        where=f"expid >= {(a-57754)*100000} and expid < {(b-57754)*100000} and ccdid=1 and qid=1 and filtercode in ('zg','zr')"
        q=A.request('exposures/t'+str(a),url,live,dict(where=where,columns='obsjd,exptime,field,filtercode,expid'),False,'ibe',1.)
        n=int(re.search(rb'RowsRetrieved\s*=\s*(\d+)',q).group(1))
        assert n<100000 and n==sum(l.strip().startswith(b'24') for l in q.splitlines())
        return n
    with ThreadPoolExecutor(2) as pool:print('Exposure rows',sum(pool.map(job,range(61041,61375,40))))
def pair():
    rows=[]
    for f in sorted((S/'exposures').glob('t*.gz')):
        raw=gzip.decompress(f.read_bytes())
        a=pd.read_csv(io.BytesIO(raw[raw.rfind(b'|')+1:]),sep=r'\s+',names=['jd','sec','field','filter','expid'])
        assert len(a)==int(re.search(rb'RowsRetrieved\s*=\s*(\d+)',raw).group(1))
        if len(a):rows.append(a)
    t=pd.concat(rows).drop_duplicates().sort_values('jd').reset_index(drop=True)
    assert t['filter'].isin(['zg','zr']).all() and t.sec.gt(0).all()
    t['mjd']=t.jd-2400000.5
    e=pd.read_csv(R/'events.csv',float_precision='round_trip')
    e['matches']=0
    for band in [0,1]:
        v=t[t['filter']==['zg','zr'][band]]
        dates=v.mjd.to_numpy()
        j=e.index[e.band.eq(band)];m=e.loc[j,'mjd'].to_numpy()
        l=np.searchsorted(dates,m-2/86400);u=np.searchsorted(dates,m+2/86400,'right')
        e.loc[j,'matches']=u-l
        k=j[u-l==1];x=v.iloc[l[u-l==1]]
        for key in ['expid','field','sec','mjd']:e.loc[k,key+'_irsa']=x[key].to_numpy()
    e['offset_s']=(e.mjd-e.mjd_irsa)*86400
    e['duplicate']=e.expid_irsa.notna()&e.duplicated(['object_id','expid_irsa'],keep=False)
    assert not e.duplicate.any()
    alerts=pd.DataFrame([row for f in sorted((S/'packets').glob('*.gz')) for row in json.loads(gzip.decompress(f.read_bytes()))]).rename(columns=lambda k:k[2:])
    alerts=alerts.assign(mjd=alerts.jd-2400000.5,band=alerts.fid-1)
    by={(o,b):v for (o,b),v in alerts.groupby(['objectId','band'])}
    for (oid,band),group in e.groupby(['object_id','band']):
        if (oid,band) not in by:continue
        a=by[oid,band]
        dif=np.abs(group.mjd.values[:,None]-a.mjd.values[None,:])
        j=(dif<=2/86400).sum(1)==1
        for col in ('exptime','field'):
            e.loc[group.index[j],col+'_fink']=pd.to_numeric(a.iloc[np.argmin(dif[j],axis=1)][col],errors='coerce').values
    conflict=e.matches.gt(1)|(e.sec_irsa.notna()&e.exptime_fink.gt(0)&(abs(e.sec_irsa-e.exptime_fink)>.01))|(e.field_fink.gt(0)&e.field_irsa.notna()&e.field_fink.ne(e.field_irsa))
    e['cost']=e.sec_irsa.fillna(e.exptime_fink.where(e.exptime_fink.gt(0))).mask(conflict)
    e['conflict']=conflict;e.to_csv(R/'timing.csv',index=False)
    times={oid:w.cost.values for oid,w in e.groupby('object_id')}
    q=pd.read_csv(R/'schedules.csv');h=pd.read_csv(R/'evidence.csv',index_col=0)
    q=q[q['mode'].isin(['ordinary','guard'])].copy()
    def cost(r):
        idx=np.fromstring(r.selected,sep=' ',dtype=int)[1:]
        w=times[r.object_id][idx]
        return sum(w),len(w)==6 and np.all(w==30.)
    q['seconds'],q['six30']=zip(*[cost(r) for r in q.itertuples()])
    q['known']=q.seconds.notna();q.to_csv(R/'timed_schedules.csv',index=False)
    eq=q.groupby('object_id').six30.all()
    z=q[q.object_id.isin(eq[eq].index)].join(h[['status','reference_class']],on='object_id')
    counts=[]
    for group,j in [('sparse',z.status.eq('sparse')),('Ibc',z.status.eq('sparse')&z.reference_class.eq('Ibc'))]:
        for mode,u in z[j].groupby('mode'):
            counts.append(dict(group=group,mode=mode,n=len(u),usable=sum(u.usable),repeated=sum(u['repeat']),precise=sum(u.precise_repeat),hours=sum(u.seconds)/3600))
    pd.DataFrame(counts).to_csv(R/'equal_time.csv',index=False)
    print('Known',e.cost.notna().sum(),'of',len(e),'events. Conflicts',sum(e.conflict),flush=True)
    print(pd.DataFrame(counts).to_string(index=False))
if __name__=='__main__':exposures('live' in sys.argv);pair()
