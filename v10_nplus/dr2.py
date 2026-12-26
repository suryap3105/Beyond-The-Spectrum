import requests,pandas as pd,io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
s=Path(__file__).resolve().parent/'sources'
def read(n):
 url="https://ztfcosmo.in2p3.fr/download/"+n.replace('/','__')
 try:
  r=requests.get(url,timeout=42)
  print(n,r.status_code,r.content[:110])
  if r.ok and b'<html' not in r.content[:200] and b'<!DOCTYPE' not in r.content[:200]:
   (s/n.split('/')[-1]).write_bytes(r.content)
   if n.endswith('.parquet'):
    import sys
    sys.path.insert(0,str(s.parent/'.reader'))
    import duckdb
    df=duckdb.read_parquet(str(s/n.split('/')[-1])).df()
    print(df.head(1).T)
    df.to_csv(s/'spec_index.csv',index=False)
 except Exception as e:print(str(e)[:170])
if __name__=='__main__':
 with ThreadPoolExecutor(2) as ex:
  list(ex.map(read,['tables/'+f for f in ['spec_dataframe.parquet','localhost_data.csv','snia_data.csv','globalhost_data.csv'] if not (s/f).exists()]))
