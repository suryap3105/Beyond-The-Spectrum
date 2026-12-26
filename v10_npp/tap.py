from registry import *
from concurrent.futures import ThreadPoolExecutor
import io,time,requests,re
def work(item):
 ids,mode=item
 assert all(re.fullmatch('ZTF[12][0-9][a-z]{7}',o) for o in ids)
 col='mag,e_mag,procstatus,sciinpseeing' if mode=='forced_photometry' else 'magpsf,sigmapsf,rb'
 sql='SELECT oid,mjd,fid,pid,ra,dec,isdiffpos,dubious,'+col+' FROM ztf.'+mode+' WHERE oid IN ('+','.join("'"+o+"'" for o in ids)+') AND fid IN (1,2) AND mjd < 60800'
 p=S/'tap'/(hashlib.sha256(sql.encode()).hexdigest()+'.csv.gz')
 if not p.exists():
  for trial in range(4):
   try:
    r=requests.get('https://tap.alerce.online/tap/sync',params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',MAXREC=200000,QUERY=sql),timeout=(15,70))
    if r.status_code==429:time.sleep(35);continue
    r.raise_for_status();b=r.content.replace(b'\r\r\n',b'\n')
    g=pd.read_csv(io.BytesIO(b))
    assert set(g.oid)<=set(ids) and len(g)<200000
    p.write_bytes(gzip.compress(b,mtime=0));time.sleep(.7);break
   except Exception as e:
    print('retry',str(e)[:77],flush=True);time.sleep(2)
 if not p.exists():return 0
 g=pd.read_csv(p,dtype={'pid':str})
 if mode=='forced_photometry':
  g.to_csv(S/'forced.csv',index=False);return len(g)
 for o in ids:
  a=g[g.oid==o]
  dest=S/'broker'/(o+'.json.gz')
  # Consistent broker selection on the entire independent frame.
  dest.write_bytes(gzip.compress(('{"detections":'+a.to_json(orient='records',double_precision=15)+'}').encode(),mtime=0))
 return len(ids)
if __name__=='__main__':
 (S/'tap').mkdir(exist_ok=True)
 a=table(S/'pool.csv');assert len(a)==1056 and a.index.is_unique
 (S/'external.csv').write_bytes((S/'pool.csv').read_bytes())
 t=pd.read_csv(P/'results/remaining45.csv');v=t[t.priority.isin(['repeat paired g/r','constrain phase'])].oid
 ids=sorted(a.index)
 with ThreadPoolExecutor(3) as ex:
  vals=list(ex.map(work,[(list(v),'forced_photometry')]+[(ids[i:i+52],'detection') for i in range(0,len(ids),52)]))
 print(vals)
