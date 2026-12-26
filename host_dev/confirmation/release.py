"""Verify public training ID cutoff and extract only the non-executable booster representation."""
import urllib.request as u,hashlib,pickletools,io,csv,re,collections,json
from pathlib import Path
D=Path('confirmation')
def fetch(n,md):
    for route in ['https://zenodo.org/records/10798425/files/'+n+'?download=1','https://zenodo.org/api/records/10798425/files/'+n+'/content','https://zenodo.org/records/10798425/files/'+n]:
        try:
            b=u.urlopen(route,timeout=45).read()
            assert hashlib.md5(b).hexdigest()==md
            return b
        except Exception as exc: print(n,exc)
    raise IOError(n)
def main():
    tab=csv.reader(io.StringIO(fetch('dataset_spec_pruned.csv','00167acfab4c77926e7e9334c0b1be3f').decode()))
    print(next(tab))
    names=[r[0] for r in tab]
    years=collections.Counter(n[:5] if re.match('ZTF[0-9]{2}',n) else '?' for n in names)
    print(len(names),years)
    assert all(re.match('ZTF(1[789]|2[0-3])',n) for n in names)
    b=fetch('model_0.pt','e7959d16b0bf600545ee86c26ae2dacd')
    y=fetch('model_0.yaml','9e71345b7cd5c9a09fd5567778915462')
    print(y.decode())
    fields=[arg for op,arg,pos in pickletools.genops(b) if isinstance(arg,str)]
    m=[s for s in fields if s.startswith('tree\nversion=')]
    print([(s[:36],len(s)) for s in fields if len(s)>300],len(m))
    assert len(m)==1
    (D/'public.txt').write_bytes(m[0].encode())
    (D/'public.yaml').write_bytes(y)
    (D/'release.json').write_text(json.dumps(dict(doi='10.5281/zenodo.10798425',years=years,n=len(names),unique=len(set(names)),model=hashlib.sha256(b).hexdigest(),booster=hashlib.sha256(m[0].encode()).hexdigest()),indent=2))
if __name__=='__main__':main()
