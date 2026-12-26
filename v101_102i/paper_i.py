"""Read published photometry tables in memory as text only."""
from fetch_i import *
import io,tarfile
def paper(code,live=False):
    raw=fetch('arxiv'+code,'https://arxiv.org/src/'+code,live=live)
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        return {f.name:t.extractfile(f).read().decode('latin1') for f in t if f.isfile() and f.name.endswith(('.tex','.txt','.dat')) and f.size<3000000}
if __name__=='__main__':
    a=paper('1911.04564','live' in sys.argv);print(list(a)[:25])
    for k,s in a.items():
        lines=s.splitlines()
        print(k,[t[:125] for t in lines if ('photometry of LSQ13abf' in t or '5639' in t)][:3])
