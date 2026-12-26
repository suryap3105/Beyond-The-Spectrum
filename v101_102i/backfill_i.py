"""Extension of the identity-only screen to the full cached historical sky, no model scores."""
from base_i import *
from acquire_h import E
from scipy.spatial import cKDTree
def registry(year):
    path=R/f'v101_102c/sources/catalogues/SN{year}.gz' if year<=2022 else R/f'v101_102e/sources/sn{year}.gz'
    h=pd.DataFrame(json.loads(gzip.decompress(path.read_bytes()))).rename(columns=lambda c:c[2:])
    h=h[h.discoverydate.str[:10].between(f'{year}-01-01',min(f'{year}-12-31','2026-12-16'))].copy()
    h['parent']=h.fullname.str.replace('^SN ','',regex=True).str.lower()
    h['dec']=pd.to_numeric(h.declination);h['ra']=pd.to_numeric(h.ra)
    log=defaultdict(list)
    rows=[]
    for name,f in h.groupby('parent'):
        r=f.iloc[0];types=set(f.type)
        if not types&{'SN Ic','SN Ib'}:continue
        alias='|'.join(sorted(set(f.internalname.fillna(''))-{''}))
        hints=set(re.findall(E.ZTF,alias))
        dupe=f.discoverydate.nunique()!=1 or len(types)>1 or max(np.linalg.norm(B.sky(f)-B.sky(f)[0],axis=1)*206264.806)>3
        reports=[(d,t) for d,t in log[name] if d.replace('/','-')>=r.discoverydate[:10]]
        rows.append(dict(parent=name,ra=r.ra,dec=r.dec,discovery=(pd.Timestamp(r.discoverydate)-pd.Timestamp('1858-11-17')).total_seconds()/86400,
            reg_type=r.type,alias_list=alias,hint=sorted(hints)[0] if hints else '',multi_id=len(hints)>1,dispute=dupe,report=str(reports),
            concordant=bool(reports) and {v for d,v in reports}==types,role='training_candidate',V11_eligible=False))
    q=pd.DataFrame(rows).set_index('parent',drop=False)
    return q
if __name__=='__main__':
    lock();q=pd.concat([registry(y) for y in range(2018,2026)])
    q['prior']=veto(q)
    q['peer']=cKDTree(B.sky(pd.concat([q,csv('frame'),csv('admission')]))).query(B.sky(q),2)[0][:,1]*206264.806<=3
    q['eligible']=~q.prior&~q.multi_id&~q.dispute&~q.peer&~(q.hint.ne('')&q.hint.duplicated(False))
    table(q,'backfill')
    print(q.groupby([q.parent.str[:4]]).agg(n=('prior','size'),new=('eligible','sum')))
    print(q[q.eligible& (q.dec>=-32)][['reg_type','alias_list']].to_string()[:880])
    print('south',' '.join(q.parent[q.eligible&(q.dec< -32)])[:1000])
