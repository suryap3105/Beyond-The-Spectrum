from base_i import *
from acquire_h import E
from html import unescape
def records(year):
    h=pd.DataFrame(json.loads(gzip.decompress((S/f'sn{year}.gz').read_bytes()))).rename(columns=lambda c:c[2:])
    h=h[h.discoverydate.str[:10].between(f'{year}-01-01',min(f'{year}-12-31','2026-12-16'))].copy()
    h['parent']=h.fullname.str.replace('^SN ','',regex=True).str.lower()
    h['dec']=pd.to_numeric(h.declination);h['ra']=pd.to_numeric(h.ra)
    text=unescape(re.sub('<[^>]*>','',gzip.decompress((S/f'log{year}.gz').read_bytes()).decode('latin1')))
    a=re.split(r'\b(20[12][0-9]/\d\d/\d\d)\b',re.sub(r'\s+',' ',text))
    log=defaultdict(list)
    for stamp,body in zip(a[1::2],a[2::2]):
        if stamp>'2026/12/16':continue
        for p,t in re.findall(r'\b(?:SN|AT)?(20[12][0-9][a-z]+)\s*\(Type ([A-Za-z0-9/ -]+)\)',body):
            log[p].append((stamp,'SN '+t.strip()))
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
    lock();q=pd.concat([records(y) for y in [2016,2017,2026]])
    assert q.index.is_unique
    q['prior']=veto(q)
    xyz=B.sky(q)
    q['neighbor']=(np.linalg.norm(xyz[:,None]-xyz[None,:],axis=2)*206264.806<=3).sum(1)>1
    q['eligible']=~q.prior&~q.multi_id&~q.dispute&~q.neighbor&~(q.hint.ne('')&q.hint.duplicated(False))
    table(q,'frame');print(q.groupby([q.parent.str[:4],'reg_type']).agg(n=('prior','size'),prior=('prior','sum'),new=('eligible','sum')))
    print(q[q.eligible][['reg_type','dec','concordant','alias_list']].to_string())
