"""Read published photometry tables in memory as text only."""
from sources_v import *
import io,tarfile
def paper(code,live=False):
    raw=fetch('arxiv'+code,'https://arxiv.org/src/'+code,live=live)
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        return {f.name:t.extractfile(f).read().decode('latin1') for f in t if f.isfile() and f.name.endswith(('.tex','.txt','.dat')) and f.size<3000000}
if __name__=='__main__':
    live='live' in sys.argv
    for code in ['2210.09402','1807.00100']:
        a=paper(code,live)
        print(list(a)[:25])
        for k,s in a.items():
            if len(s)>2200:print(k,[t[:110] for t in s.splitlines() if 'photometry' in t.lower() and ('tab' in t.lower() or 'availab' in t.lower())][:3])
