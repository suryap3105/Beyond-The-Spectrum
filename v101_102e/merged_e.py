"""Disjoint type-enriched historical acquisition. No model outputs used in enrollment."""
import base_e as core
from base_e import *
R=core.R=R/'merged';R.mkdir(exist_ok=True)
F.S=S/'merged';F.S.mkdir(exist_ok=True)
def frame():
    v=pd.DataFrame(json.loads(gzip.decompress((S/'sn2026.gz').read_bytes()))).rename(columns=lambda c:c[2:])
    v=v.loc[v.discoverydate.str[:10].between('2026-01-01','2026-08-31')].copy()
    v['parent']=v.fullname.str.replace('^SN ','',regex=True).str.lower()
    v['discovery']=H.day(v.discoverydate);v['ra']=pd.to_numeric(v.ra,errors='coerce');v['dec']=pd.to_numeric(v.declination,errors='coerce')
    v=v[v.parent.str.fullmatch('2026[a-z]+')&v.dec.between(-32,90)&v.ra.between(0,360,inclusive='left')]
    v=v[['parent','ra','dec','discovery','type','internalname']].rename(columns={'internalname':'alias_list'})
    v['alias_list']=v.alias_list.fillna(''); v['candidate_class']=v.type.fillna('').map(family)
    g=v.groupby('parent')
    aliases=g.alias_list.agg(lambda vals:'|'.join(sorted(set(vals)-{''})))
    v['duplicate']=g.type.transform('nunique').gt(1)|g.discovery.transform('nunique').gt(1)
    v['offset']=np.linalg.norm(B.sky(v)-B.sky(v.drop_duplicates('parent').set_index('parent').loc[v.parent]),axis=1)*206264.806
    v['duplicate'] |= v.groupby('parent').offset.transform('max').gt(3)
    v=v.drop_duplicates('parent').set_index('parent',drop=False);v.index.name='candidate'
    v['alias_list']=aliases
    hints=v.alias_list.str.findall(ZTF).map(lambda a:sorted(set(a)))
    v['hint']=hints.map(lambda a:a[0] if len(a)==1 else '');v['multi_id']=hints.str.len().gt(1)
    v['prior']=screen(v)|v.duplicate|v.multi_id|(v.hint.ne('')&v.hint.duplicated(False))
    v['role']=v.parent.map(role);v['rank']=v.parent.map(lambda p:dig('sample',p))
    v['V11_eligible']=False;v['selected']=False;v['probability']=0.
    for c,a in v[(~v.prior)&v.candidate_class.isin(B.CL)].groupby('candidate_class'):
        n=len(a) if c=='Ibc' else min(len(a),300)
        v.loc[a.index,'probability']=n/len(a);v.loc[a.sort_values('rank').head(n).index,'selected']=True
    output(v,'frame');q=v[v.selected].sort_values('rank').copy()
    output(q,'draw');lock('sample',[P/'design.json',P/'protocol.json',S/'sn2026.gz',R/'draw.csv',R/'frame.csv',D/'reproduction.json',P/'base_e.py',P/'merged_e.py'])
    print('Merged draw',len(v),len(q),pd.crosstab(q.candidate_class,q.role),flush=True)
def lookup(live):
    check('sample');q=read('draw');q.alias_list=q.alias_list.fillna('')
    def get(i):
        form="1=CONTAINS(POINT('ICRS',meanra,meandec),CIRCLE('ICRS',{:.8f},{:.8f},0.000834))"
        query="SELECT oid,meanra,meandec,firstmjd FROM ztf.object WHERE firstmjd < 61375 AND ("+' OR '.join(form.format(r.ra,r.dec) for r in q.iloc[i:i+32].itertuples())+")"
        return F.csv(query,f'cone_{i:04}',live)
    with ThreadPoolExecutor(2) as pool:pieces=list(pool.map(get,range(0,len(q),32)))
    v=pd.concat([p for p in pieces if len(p)]).drop_duplicates().rename(columns={'meanra':'ra','meandec':'dec'}).set_index('oid')
    assert v.index.is_unique;output(v,'counterparts')
    dist,ix=cKDTree(B.sky(v)).query(B.sky(q),k=2)
    q['sep']=dist[:,0]*206264.806;q['second']=dist[:,1]*206264.806
    q['oid']=v.index.to_numpy()[ix[:,0]];q.loc[q.sep>3,'oid']=None
    q['match']=np.select([q.oid.isna(),q.second.le(3),q.oid.duplicated(False),q.hint.notna()&q.oid.ne(q.hint)],['missing','ambiguous','shared','conflict'],default='match')
    x=q[q.match=='match'].set_index('oid').copy();x.index.name='object_id'
    x['ref_ra']=x.ra;x['ref_dec']=x.dec;x['ra']=v.ra;x['dec']=v.dec;x['firstmjd']=v.firstmjd
    x['prior']=screen(x)
    x['final']=np.select([x.prior,~x.index.str.fullmatch(ZTF)],['previous','invalid'],default='fetch')
    q.loc[x.parent,'match']=x.final.values;output(q,'matches')
    x=x[x.final.eq('fetch')].copy()
    assert x.index.is_unique and x.parent.is_unique
    x['MWEBV']=L.calibrate(x);output(x,'requests')
    print(pd.crosstab(q.candidate_class,q.match),flush=True)
    lock('linkage',[R/'sample.json',R/'requests.csv',R/'matches.csv',R/'counterparts.csv'])
def photos(live):
    check('linkage');ids=sorted(read('requests').index)
    def get(arg):
        t,i=arg;keys=ids[i:i+50];assert all(re.fullmatch(ZTF,k) for k in keys)
        q=f"SELECT {F.COLS[t]} FROM ztf.{t} WHERE oid IN ("+','.join("'"+k+"'" for k in keys)+") AND fid IN (1,2) AND mjd < 61375"
        z=F.csv(q,f'parents_{t}_{i:04}',live)
        assert set(z.oid)<=set(keys) and z.mjd.lt(END).all()
        return len(z)
    with ThreadPoolExecutor(2) as pool:counts=list(pool.map(get,[(t,i) for t in F.COLS for i in range(0,len(ids),50)]))
    print('Photometry',sum(counts),flush=True)
    lock('photometry',[R/'linkage.json',P/'merged_e.py',*sorted(F.S.glob('*'))])
if __name__=='__main__':
    if 'resume' not in sys.argv:frame()
    lookup('live' in sys.argv);photos('live' in sys.argv)
