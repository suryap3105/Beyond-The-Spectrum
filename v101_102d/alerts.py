"""Recover public visits from the historical sparse roster only. No labels in any query."""
from survey import *
url="https://tap.alerce.online/tap/sync"
tables={"non_detection":"oid,fid,mjd,diffmaglim",
"detection":"oid,fid,mjd,candid,pid,diffmaglim,isdiffpos,ra,dec,magpsf,sigmapsf,rb,drb,dubious,parent_candid,has_stamp",
"forced_photometry":"oid,fid,mjd,pid,ra,dec,mag,e_mag,isdiffpos,dubious,parent_candid,rfid,sciinpseeing,magzpsci,magzpsciunc,magzpscirms,diffmaglim,programid,procstatus,distnr,magnr"}
def jobs(x):
    for table in tables:
        for cohort,end in [('development',60675),('retrospective',61375)]:
            ids=sorted(x.index[(~x.Q_D)&x.cohort.eq(cohort)])
            for j in range(0,len(ids),65):
                part=ids[j:j+65]
                q=f"SELECT {tables[table]} FROM ztf.{table} WHERE oid IN ("+",".join("'"+s+"'" for s in part)+f") AND fid IN (1,2) AND mjd < {end}"
                yield part,end,q,S/'tap'/f"{table}_{cohort[:3]}_{j:04}.csv.gz"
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
    (S/'tap').mkdir(exist_ok=True,parents=True)
    x=target()
    todo=list(jobs(x))
    with ThreadPoolExecutor(2) as w:
        a=[]
        for n in w.map(fetch,todo):
            a.append(n)
            if len(a)%12==0:print("TAP",len(a),"/",len(todo),sum(a),"failed",a.count(-1),flush=True)
    if min(a)<0:raise RuntimeError('Incomplete TAP downloads')
    print('TAP',len(a),sum(a))
    (S/'tap.done').write_text(str(len(a)))
