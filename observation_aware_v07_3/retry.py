"""One rate-limited pass on transient IRSA server failures."""
from pathlib import Path
import urllib.request,json,hashlib,datetime,time
D=Path(__file__).resolve().parent
if (D/'manifest.sha256').exists():raise SystemExit('sealed')
s=D/'sources'
log=[]
for x in json.loads((s/'ztf.json').read_text()):
    if not x['status'].startswith(('HTTP Error 503','HTTP Error 500')):continue
    name=x['name'];url=x['url'].replace('size=90arcsec','size=72arcsec')
    row=dict(name=name,url=url,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    time.sleep(1.5)
    try:
        with urllib.request.urlopen(url,timeout=35) as stream:b=stream.read(1200001)
        if len(b)>1200000 or not b.startswith(b'SIMPLE'):raise ValueError('no FITS stamp')
        with (s/name).open('xb') as f:f.write(b)
        row.update(status='RETAINED',sha256=hashlib.sha256(b).hexdigest(),size=len(b))
    except Exception as e:row['status']=str(e)[:120]
    log.append(row)
(s/'retry.json').write_text(json.dumps(log,indent=2)+'\n',encoding='utf8')
print(len(log),sum(x['status']=='RETAINED' for x in log))
