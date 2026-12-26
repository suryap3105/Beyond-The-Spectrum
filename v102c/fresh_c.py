"""Study-only BTS controls. Calendar-limited, no query on excluded identities."""
from core_c import *
from linkage import protect,family
from astropy.coordinates import SkyCoord
from dust import calibrate
from datetime import datetime,timezone
import gzip,io,requests,time
def now():return datetime.now(timezone.utc).isoformat()
def writeonce(f,b):
    if f.exists():raise FileExistsError(f)
    tmp=f.with_suffix(f.suffix+'.part')
    tmp.write_bytes(b);tmp.replace(f)
def select():
    verify()
    a=pd.read_csv(J/'sources/additional/bts_all.csv').set_index("ZTFID")
    h=records();b=df(A/'screen.csv.gz');u=df(A/'outside_screen.csv');o=T.read()
    a['parent']=a.IAUID.str.replace(r'^(?:AT|SN)\s*','',regex=True).str.lower()
    a['peak']=pd.to_numeric(a.peakt,errors='coerce')+57999.5
    a=a[a.parent.str.fullmatch(r"20[12]\d[a-z]+",na=False)&(a.peak<60675)&~a.index.isin(h.index)]
    c=SkyCoord(a.RA,a.Dec,unit=('hourangle','deg'))
    a['ra']=c.ra.deg;a['dec']=c.dec.deg
    a['aliases']=a.index+'|'+a.parent
    # protect() has legacy eligibility fields. Use only its exclusion columns, never its admission flag.
    a['alias_list']='';a['old']=False;a['conflict']=False;a['unusable']=True;a['truth']=a.type.map(family);a['bound']=np.nan;a['early_record']=False;a['complete_followup']=False
    a=protect(a)
    a['known']=B.veto(a,b.assign(aliases=b.index+'|'+b.parent.fillna('')))|B.veto(a,u.assign(aliases=u.index+'|'+u.parent.fillna('')))
    a['known']|=B.veto(a,h.assign(aliases=h.index+'|'+h.parent))
    z=a[~a.veto&~a.taxonomy_hold&~a.known&a.truth.isin(B.CL)].copy()
    z=z[z.index.str.fullmatch(r'ZTF[12][0-9][a-z]{7}')].copy()
    assert z.index.is_unique and z.parent.is_unique and not z.truth.eq('Ibc').any()
    w=pd.read_csv(ROOT/'v101_102r/sources/wise.csv',skipinitialspace=True,low_memory=False)
    w=w[w.Public.eq('Y')&w['Spec. type'].eq('Object')&w['Spec. ID'].notna()].copy()
    w['parent']=w['IAU name'].str.replace(r'^(?:AT|SN)\s*','',regex=True).str.lower()
    w['class0']=w['Obj. Type'].fillna('').str.strip().replace(B.CONTROL).map(family)
    name=dict(w.groupby('parent').class0.apply(set))
    z['disputed']=[bool(name.get(r.parent,set())-{'',r.truth}) for r in z.itertuples()]
    z['spectrum_record']=z.parent.isin(name)
    z=z[~z.disputed].copy()
    z['MWEBV']=calibrate(z)
    z.index.name='object_id'
    dump(z[['parent','truth','type','spectrum_record','peak']],'external_labels',True)
    dump(z[['ra','dec','MWEBV']],'external_positions',True)
    print('Independent controls after veto',len(z),z.truth.value_counts().to_dict(),flush=True)
    return sorted(z.index)
url="https://tap.alerce.online/tap/sync"
def jobs(ids):
    for name,fields in [('detection','oid,mjd,fid,candid,pid,ra,dec,magpsf,sigmapsf,rb,isdiffpos,diffmaglim,rfid,dubious'),('non_detection','oid,fid,mjd,diffmaglim')]:
        for j in range(0,len(ids),65):
            part=ids[j:j+65]
            q=f"SELECT {fields} FROM ztf.{name} WHERE oid IN ("+",".join("'"+k+"'" for k in part)+") AND fid IN (1,2) AND mjd < 60675"
            yield part,60675,q,S/f'{name}_{j:04}.csv.gz'
def fetch(job):
    ids,end,q,path=job
    digest=hashlib.sha256(q.encode()).hexdigest()
    info=path.with_suffix('.json')
    if path.exists() and info.exists():
        m=json.loads(info.read_text())
        assert m['query_hash']==digest and m['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
        return m['n']
    for k in range(5):
        try:
            r=requests.get(url,params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',MAXREC=200000,QUERY=q),timeout=(15,85))
            if r.status_code==429:time.sleep(max(30,int(r.headers.get('Retry-After',30))));continue
            r.raise_for_status()
            x=pd.read_csv(io.BytesIO(r.content),dtype={'candid':str,'parent_candid':str})
            if 'oid' not in x or len(x)>=200000 or not set(x.oid)<=set(ids) or not x.mjd.lt(end).all():raise ValueError(r.text[:140])
            data=gzip.compress(r.content.replace(b'\r\r\n',b'\n'),mtime=0)
            writeonce(path,data)
            m=dict(queried=now(),query_hash=digest,sha256=hashlib.sha256(data).hexdigest(),n=len(x),ids=ids,end=end)
            writeonce(info,json.dumps(m).encode())
            time.sleep(.7)
            return len(x)
        except (requests.RequestException,ValueError,KeyError) as e:
            if k==4:print("Failed",path.name,str(e)[:120]);return -1
            time.sleep(3*(k+1))
    return -1

if __name__=='__main__':
    ids=select()
    with ThreadPoolExecutor(2) as pool:
        n=list(pool.map(fetch,jobs(ids)))
    assert min(n)>=0
    print('Completed',len(n),'batches',sum(n),'observations')
    (S/'queries.done').write_text(str(len(n)))
