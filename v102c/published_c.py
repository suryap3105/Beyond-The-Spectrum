from core_c import *
from astropy.io import fits
import requests,tarfile,io
def fetch():
    url='https://content.cld.iop.org/journals/0004-637X/886/2/152/revision3/apjab4cf5t5fits.tar.gz'
    p=S/'yao2019.tar.gz'
    if not p.exists():
        r=requests.get(url,timeout=(18,90))
        r.raise_for_status()
        assert r.content[:2]==b'\x1f\x8b'
        p.write_bytes(r.content)
        p.with_suffix('.json').write_text(json.dumps(dict(url=url,sha256=B.sha(p))))
    assert B.sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
    return p
if __name__=='__main__':
    with tarfile.open(fetch(),'r:gz') as t:
        files=[f for f in t if f.isfile() and f.name.endswith('.fits')]
        print(len(files),files[0].name,files[-1].name)
        with fits.open(io.BytesIO(t.extractfile(files[0]).read())) as a:
            print(a.info());print(a[1].columns);print(a[1].data[:2])
            print(str(a[0].header)[:870])
