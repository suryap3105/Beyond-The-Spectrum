from base_i import *
from acquire_h import E
from concurrent.futures import ThreadPoolExecutor
def ztf(q,live):
    E.F.S=S/'tap';E.F.S.mkdir(exist_ok=True)
    q=q[q.dec>=-35].copy()
    predicate="1=CONTAINS(POINT('ICRS',meanra,meandec),CIRCLE('ICRS',{:.8f},{:.8f},0.000834))"
    query="SELECT oid,meanra,meandec,firstmjd FROM ztf.object WHERE firstmjd < 61391 AND ("+' OR '.join(predicate.format(r.ra,r.dec) for r in q.itertuples())+")"
    obj=E.F.csv(query,'cone',live).rename(columns={'meanra':'ra','meandec':'dec'}).set_index('oid')
    assert obj.index.is_unique
    q['oid']='';q['match']='missing'
    for name,row in q.iterrows():
        g=obj[np.linalg.norm(B.sky(obj)-B.sky(q.loc[[name]])[0],axis=1)*206264.806<=3]
        if len(g)==1:
            o=g.index[0];q.at[name,'oid']=o
            q.at[name,'match']='matched' if (not row.hint or row.hint==o) and re.fullmatch(E.ZTF,o) else 'conflict'
        if len(g)>1:q.at[name,'match']='ambiguous'
    q.loc[q.oid.ne('')&q.oid.duplicated(False),'match']='shared'
    table(q,'ztf_matches')
    x=q[q.match=='matched'].set_index('oid').copy()
    if x.empty:return
    x['ref_ra']=x.ra;x['ref_dec']=x.dec;x['ra']=obj.ra;x['dec']=obj.dec
    x['prior']=veto(x);t=x[~x.prior]
    assert t.index.is_unique
    if not len(t):return
    qry="SELECT "+E.F.COLS['detection']+" FROM ztf.detection WHERE oid IN ("+','.join("'"+k+"'" for k in sorted(t.index))+") AND fid IN (1,2) AND mjd < 61391"
    rows=E.F.csv(qry,'detections',live);assert set(rows.oid)<=set(t.index)
    raw=E.V.format_flux(rows[E.V.good_position(rows,t)],False)
    triggers=raw[raw.flux>=3*raw.err].groupby('oid').mjd.min();raw=E.V.between(raw,triggers)
    table(raw,'ztf_points')
    print(t[['parent','reg_type','concordant']].join(triggers).join(raw.groupby(['oid','band']).size().unstack()),flush=True)
def rubin(q,live):
    url='https://api.lsst.fink-portal.org/api/v1/'
    stats=[]
    for name,row in q.sort_values('dec').iterrows():
        try:
            key='rubin_'+name
            a=json.loads(fetch(key,url+'conesearch',dict(ra=str(row.ra),dec=str(row.dec),radius='3',columns='r:diaObjectId,r:midpointMjdTai,r:ra,r:dec'),True,live))
            ids=sorted({str(t['r:diaObjectId']) for t in a})
            print(name,ids,flush=True)
            stats.append(dict(parent=name,ids='|'.join(ids),n=len(ids),error=''))
            time.sleep(.35 if live else 0)
        except Exception as e:
            print(name,str(e)[:180]);stats.append(dict(parent=name,ids='',n=-1,error=str(e)[:120]))
            if len(stats)>=3 and all(r['n']<0 for r in stats[-3:]):break
    table(stats,'rubin_matches')
    ids=[r['ids'] for r in stats if r['n']==1]
    if ids:
        a=json.loads(fetch('lsst_points',url+'sources',dict(diaObjectId=','.join(ids),columns='r:diaObjectId,r:midpointMjdTai,r:psfFlux,r:psfFluxErr,r:ra,r:dec,r:band'),True,live))
        print('Rubin samples',len(a),a[:1],flush=True)
if __name__=='__main__':
    lock();live='live' in sys.argv;q=csv('frame').fillna('').set_index('parent',drop=False);q=q[q.eligible&q.parent.str.startswith('2026')]
    with ThreadPoolExecutor(2) as w:
        jobs=[w.submit(f,q.copy(),live) for f in [rubin,ztf]]
        for j in jobs:j.result()
