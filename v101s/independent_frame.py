"""Additional historical cross-source audit. No prospective queries or inference-time labels."""
from shared import *
from linkage import find_evidence,protect,ZTF
from concurrent.futures import ThreadPoolExecutor
import requests,re,time,io,gzip
U=S/'additional';U.mkdir(exist_ok=True)
def catalogue():
    p=U/'bts_all.csv'
    if not p.is_file():
        r=requests.get("https://sites.astro.caltech.edu/ztf/bts/explorer.php",params=dict(f='s',format='csv',startpeakdate='2018-01-01',endpeakdate='2024-12-31',subsample='all'),timeout=(15,100))
        r.raise_for_status()
        if b'ZTFID,IAUID' not in r.content[:100]:raise ValueError('Unexpected BTS response')
        p.write_bytes(r.content)
        (U/'bts_all.json').write_text(json.dumps(dict(queried=datetime.datetime.now(datetime.timezone.utc).isoformat(),url=r.url,sha256=B.sha(p))))
    a=pd.read_csv(p)
    a['peak']=pd.to_numeric(a.peakt,errors='coerce')+57999.5
    a['year']=pd.to_datetime(a.peak,unit='D',origin='1858-11-17',errors='coerce').dt.year
    a['family']=a.type.fillna('').map(family)
    a['in_frame']=a.ZTFID.isin(df(R/'frame.csv.gz').index)
    a['in_training_pool']=a.ZTFID.isin(df(R/'parents.csv').index)
    print('All BTS',len(a),a.type.value_counts(dropna=False).head(12).to_dict(),a.year.value_counts().to_dict())
    a.groupby(['year','type','family'],dropna=False).agg(n=('ZTFID','size'),in_frame=('in_frame','sum'),known=('in_training_pool','sum')).to_csv(R/'bts_census.csv')
    return a
def select():
    # Construct an external pool from person-independent historical spectral metadata, before seeing alert availability.
    w=pd.read_csv(PR/'sources/wise.csv',skipinitialspace=True,low_memory=False)
    rec=json.loads((PR/'sources/records.json').read_text())
    date=mjd(rec['wise.csv']['commit_time'])
    w=w[(w.Public=='Y')&(w['Spec. type']=='Object')&w['Spec. ID'].notna()&day(w['Creation date']).le(date)].copy()
    w['object_id']=w['Internal name/s'].fillna('').str.findall(ZTF)
    w=w.explode('object_id').dropna(subset=['object_id']).drop_duplicates('object_id').set_index('object_id')
    w=w.rename(columns={'Obj. RA':'ra','Obj. DEC':'dec'})[['ra','dec']].dropna()
    s=df(R/'screen.csv.gz')
    w=w[~w.index.isin(s.index)].copy()
    w['trigger']=np.nan;w['archive_max']=60675.;w['usable']=False
    v=protect(find_evidence_external(w))
    v['roster_hit']=B.veto(v,s.assign(aliases=s.index+'|'+s.parent.fillna('')))
    v['keep']=~v.roster_hit&~v.veto&~v.old&~v.conflict&v.truth.isin(B.CL)&v.bound.le(B.DATE)&v.parent.notna()&v.spec_record.notna()&~v.taxonomy_hold
    dump_frame(v,'outside_screen.csv')
    print('Nonoverlap',len(w),v[v.keep].truth.value_counts().to_dict())
    ids=sorted(set(v.index[v.keep])|set(df(R/'review_queue.csv').query("reason=='prior_record'").index))
    assert all(re.fullmatch(ZTF,i) for i in ids)
    return ids
def find_evidence_external(w):
    # Use the identical linker with a different history output. Do not overwrite the locked ledger.
    import linkage
    def save(f,name):dump_frame(f,'outside_evidence.csv.gz')
    original=linkage.dump_frame
    try:
        linkage.dump_frame=save
        return linkage.find_evidence(w)
    finally:linkage.dump_frame=original
def fetch(ids):
    q="SELECT oid,mjd,fid,candid,pid,ra,dec,magpsf,sigmapsf,rb,drb,isdiffpos,diffmaglim,rfid,dubious FROM ztf.detection WHERE oid IN ("+','.join("'"+i+"'" for i in ids)+") AND fid IN (1,2) AND mjd < 60675"
    key=hashlib.sha256(q.encode()).hexdigest()
    out=U/(key[:20]+'.csv.gz')
    meta=U/(key[:20]+'.json')
    if out.exists() and meta.exists():
        record=json.loads(meta.read_text())
        assert record['ids']==ids and record['sha256']==B.sha(out) and record['query']==key
        return len(pd.read_csv(out))
    for k in range(4):
        try:
            r=requests.get('https://tap.alerce.online/tap/sync',params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',MAXREC=200000,QUERY=q),timeout=(15,70))
            if r.status_code==429:time.sleep(25);continue
            r.raise_for_status()
            a=pd.read_csv(io.BytesIO(r.content))
            if 'oid' not in a or not set(a.oid)<=set(ids) or len(a)>=200000 or not a.mjd.lt(60675).all():raise ValueError(r.text[:120])
            out.write_bytes(gzip.compress(r.content.replace(b'\r\r\n',b'\n'),mtime=0))
            meta.write_text(json.dumps(dict(ids=ids,query=key,sha256=B.sha(out),retrieved=datetime.datetime.now(datetime.timezone.utc).isoformat())))
            time.sleep(.8)
            return len(a)
        except Exception as e:
            print('retry',str(e)[:88])
            if k==3:raise
            time.sleep(3*(k+1))
    raise ValueError('TAP limited')
if __name__=='__main__':
    C.verify(R/'design_seal.json')
    ids=select()
    with ThreadPoolExecutor(2) as w:
        b=w.submit(catalogue)
        count=sum(w.map(fetch,[ids[i:i+60] for i in range(0,len(ids),60)]))
        b.result()
    print('Additional alert rows',count,'objects requested',len(ids))
