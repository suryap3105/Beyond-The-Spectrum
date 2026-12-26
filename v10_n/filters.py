"""Optional one-time retrieval of public Pan-STARRS filter responses."""
from pathlib import Path
import urllib.request, gzip, re, json, hashlib
D=Path(__file__).resolve().parent/'responses'
def get():
    D.mkdir(exist_ok=True)
    for band in 'griz':
        path=D/(band+'.gz')
        if path.exists():
            continue
        url='https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=PAN-STARRS/PS1.'+band
        with urllib.request.urlopen(url,timeout=35) as response:
            data=response.read()
        assert len(re.findall(b'<TR>',data))>30 and ('PS1.'+band).encode() in data, data[:240]
        path.write_bytes(gzip.compress(data,mtime=0))
        path.with_suffix('.json').write_text(json.dumps(dict(url=url,sha256=hashlib.sha256(data).hexdigest()),indent=2))
        print(band,len(data))
if __name__=='__main__':
    get()
