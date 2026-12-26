"""Public IRSA difference and reference stamps only. Keep failed requests."""
from pathlib import Path
import urllib.request,json,concurrent.futures,hashlib,datetime
from astropy.table import Table
D=Path(__file__).resolve().parent
if (D/'manifest.sha256').exists():raise SystemExit('sealed')
s=D/'sources'
(s/'ztf').mkdir(exist_ok=True)
urls={}
for file in sorted(s.glob('*_science.tbl')):
    n=file.name.split('_')[0]
    for x in Table.read(file,format='ascii.ipac'):
        f=str(x['filefracday']);field=str(x['field']).zfill(6)
        b=x['filtercode'];ccd=str(x['ccdid']).zfill(2);q=x['qid']
        for product in ['diff','ref']:
            url='https://irsa.ipac.caltech.edu/ibe/data/ztf/products/'
            if product=='diff':
                name=f'ztf_{f}_{field}_{b}_c{ccd}_o_q{q}_scimrefdiffimg.fits.fz'
                url+=f'sci/{f[:4]}/{f[4:8]}/{f[8:]}/'+name
            else:
                name=f'ztf_{field}_{b}_c{ccd}_q{q}_refimg.fits'
                url+=f'ref/{field[:3]}/field{field}/{b}/ccd{ccd}/q{q}/'+name
            urls['ztf/'+n+'_'+name]=url+f"?center={x['in_ra']},{x['in_dec']}&size=90arcsec&gzip=false"
def get(name):
    row=dict(name=name,url=urls[name],utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    try:
        with urllib.request.urlopen(urls[name],timeout=28) as stream:b=stream.read(1200001)
        if len(b)>1200000 or not b.startswith(b'SIMPLE'):raise ValueError('no FITS stamp')
        (s/name).write_bytes(b)
        row.update(status='RETAINED',sha256=hashlib.sha256(b).hexdigest(),size=len(b))
    except Exception as e:row['status']=str(e)[:120]
    return row
with concurrent.futures.ThreadPoolExecutor(3) as pool:log=list(pool.map(get,urls))
(s/'ztf.json').write_text(json.dumps(log,indent=2)+'\n',encoding='utf8')
print(len(log),sum(x['status']=='RETAINED' for x in log))
