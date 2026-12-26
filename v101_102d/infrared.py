"""Pre-ZTF near-infrared galaxy census. Huchra et al. 2012, 2MRS Table 3."""
from survey import *
url="https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/ApJS/199/26/table3&-out.max=unlimited&-out=ID,RAJ2000,DEJ2000,Riso,b%2Fa,cz,e_cz,n_cz,r_cz"
path=S/'2mrs.tsv.gz'
def read_table(raw):
    rows=[q for q in raw.decode('utf-8',errors='replace').splitlines() if q.strip() and not q.startswith('#')]
    assert 'km/s' in rows[1] and '[arcsec]' in rows[1]
    table=pd.read_csv(io.StringIO('\n'.join([rows[0]]+rows[3:])),sep='\t',skipinitialspace=True,dtype={'ID':str})
    assert {'ID','RAJ2000','DEJ2000','Riso','b/a','cz','e_cz'}<=set(table)
    return table
if __name__=='__main__':
    if not path.is_file():
        r=requests.get(url,timeout=(10,120))
        r.raise_for_status()
        x=read_table(r.content)
        print(len(x),x.head(2))
        assert len(x)>=44000 and b'publication_date=2017-09-19' in r.content
        writeonce(path,gzip.compress(r.content,mtime=0))
        (S/'2mrs.json').write_text(json.dumps(dict(url=url,queried=now(),n=len(x),raw_sha256=hashlib.sha256(r.content).hexdigest())))
    print('2MRS rows',len(read_table(gzip.decompress(path.read_bytes()))))
