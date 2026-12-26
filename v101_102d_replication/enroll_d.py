"""Two-phase historical replication. Fix identity sample and model assignment before outcome lookup."""
from common_d import *
def enroll():
    prepare()
    v=pd.DataFrame([(p,r['d:ra'],r['d:declination'],r['d:discoverydate'],r['d:internalname']) for p,r in registry()],
        columns=['parent','ra','dec','date','alias_list'])
    for key in ['ra','dec']:v[key]=pd.to_numeric(v[key],errors='coerce')
    v['discovery']=H.day(v.date)
    v=v.dropna(subset=['ra','dec','discovery']).sort_values(['parent','discovery','ra','dec'],kind='stable')
    z=v.drop_duplicates('parent').set_index('parent')[['ra','dec','discovery']].copy()
    z['span']=v.assign(dist=np.linalg.norm(B.sky(v)-B.sky(z.loc[v.parent]),axis=1)*206264.806).groupby('parent').dist.max()
    z['alias_list']=v.groupby('parent').alias_list.agg(lambda w:'|'.join(sorted(set(w.dropna().astype(str))-{'nan','None',''})))
    hints=z.alias_list.str.findall(ZTF).apply(lambda w:sorted(set(w)))
    z['multi_id']=hints.str.len()>1
    z['hint']=hints.apply(lambda w:w[0] if len(w)==1 else '')
    z['duplicate_id']=z.hint.ne('')&z.hint.duplicated(False)
    z['parent']=z.index;z.index.name='candidate'
    z['V11_eligible']=False
    z.to_csv(R/'positions.csv.gz',compression=dict(method='gzip',mtime=0))
    x=z[z.discovery.between(START,60948,inclusive='left')&z.dec.ge(-32)].copy()
    x=prior(x)
    x['blocked']=x.prior|x.span.gt(3)|x.duplicate_id|x.multi_id
    x['stratum']=np.where(x.hint.ne(''),'linked','unlinked')
    x['rank']=[digest('sample',p) for p in x.index]
    x['fold']=[int(digest('fold',p)[:10],16)%5 for p in x.index]
    x['assigned']=[['ordinary','guard'][int(digest('arm',p)[:10],16)%2] for p in x.index]
    x['draw']=False;x['probability']=0.
    a=x[~x.blocked]
    print('Frame',len(z),len(x),len(a),a.stratum.value_counts().to_dict(),flush=True)
    groups=[(a,4000 if len(a)>4500 else len(a))]
    if sum(a.stratum=='unlinked')>len(a)/2 and len(a)>4500:
        groups=[(a[a.stratum=='linked'],3000),(a[a.stratum=='unlinked'],1000)]
    for t,n in groups:
        if not len(t):continue
        x.loc[t.index,'probability']=min(n/len(t),1)
        x.loc[t.sort_values('rank').head(n).index,'draw']=True
    x=x.drop(columns=['truth'])
    save(x,'frame');q=x[x.draw].sort_values('rank')
    save(q,'draw');print('Enrolled',q.groupby(['stratum','assigned']).size(),flush=True)
    lock('enrollment',[C/'reproduction.json',C/'schedule_c.py',P/'design.json',P/'enroll_d.py',P/'common_d.py',R/'frame.csv',R/'draw.csv',*list((S/'registry').glob('*'))])
def lookup(live):
    check('enrollment');q=dload('draw');F.S.mkdir(exist_ok=True)
    def cone(i):
        form="1=CONTAINS(POINT('ICRS',meanra,meandec),CIRCLE('ICRS',{:.8f},{:.8f},0.000834))"
        query="SELECT oid,meanra,meandec,firstmjd FROM ztf.object WHERE firstmjd < 61040 AND ("+' OR '.join(form.format(r.ra,r.dec) for r in q.iloc[i:i+32].itertuples())+")"
        a=F.csv(query,f'cone_{i:04}',live)
        if i%512==0:print('Broker cone',i,len(a),flush=True)
        return a
    with ThreadPoolExecutor(2) as pool:pieces=list(pool.map(cone,range(0,len(q),32)))
    v=pd.concat([p for p in pieces if len(p)]).drop_duplicates().rename(columns={'meanra':'ra','meandec':'dec'}).set_index('oid')
    assert v.index.is_unique and v.firstmjd.lt(END).all()
    save(v,'counterparts')
    dist,ix=cKDTree(B.sky(v)).query(B.sky(q),k=2)
    q['sep']=dist[:,0]*206264.806;q['second']=dist[:,1]*206264.806
    q['oid']=v.index.to_numpy()[ix[:,0]];q.loc[q.sep>3,'oid']=None
    q['match']=np.select([q.oid.isna(),q.second.le(3),q.oid.duplicated(False),q.hint.notna()&q.oid.ne(q.hint)],
                          ['missing','ambiguous','shared','conflict'],default='match')
    x=q[q.match=='match'].set_index('oid').copy();x.index.name='object_id'
    x['ref_ra']=x.ra;x['ref_dec']=x.dec;x['ra']=v.ra;x['dec']=v.dec;x['firstmjd']=v.firstmjd
    x=prior(x);x['final']=np.select([x.prior,~x.index.str.fullmatch(ZTF)],['previous','invalid'],default='fetch')
    q.loc[x.parent,'match']=x.final.values;save(q,'matches')
    x=x[x.final.eq('fetch')].drop(columns=['truth'])
    assert x.index.is_unique and x.parent.is_unique and not x.prior.any()
    x['MWEBV']=L.calibrate(x);save(x,'requests')
    print(q.match.value_counts(),flush=True)
    lock('linkage',[R/'enrollment.json',R/'requests.csv',R/'matches.csv',R/'counterparts.csv'])
if __name__=='__main__':
    if 'lookup' not in sys.argv:enroll()
    if 'enroll' not in sys.argv:lookup('live' in sys.argv)
