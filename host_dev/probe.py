"""Only public galaxy services and column metadata. No study coordinate is loaded."""
import urllib.request as req, urllib.parse as up, json,gzip
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parents[1]
q="SELECT TOP 1 p.petroRad_r,p.expAB_r,p.expPhi_r,p.fracDev_r,p.deVAB_r,p.deVPhi_r,ph.photoErrorClass,ph.nnCount,ph.zErr,s.zWarning FROM PhotoObjAll p LEFT JOIN Photoz ph ON ph.objID=p.objID LEFT JOIN SpecObj s ON s.bestobjid=p.objid WHERE p.type=3"
url='https://skyserver.sdss.org/dr14/SkyServerWS/SearchTools/SqlSearch?'
def call(query):
    try:
        with req.urlopen(query,timeout=25) as f:
            first=f.read(1200).decode(errors='replace')
            print(up.urlsplit(query).hostname,f.status,first.splitlines()[0:2] if 'SqlSearch' in query else first[:100])
    except Exception as e:print(up.urlsplit(query).hostname,type(e).__name__,str(e)[:180])
if __name__=='__main__':
    print('2MRS catalogue metadata')
    with gzip.open(root/'v101_102d/sources/2mrs.tsv.gz','rt',errors='ignore') as f:
        for line in f:
            if line.startswith(('#Column','#INFO')):print(line.strip()[:120])
            if not line.startswith('#') and line.strip():break
    with gzip.open(root/'v101_102d/sources/dr14/q00000.json.gz') as f:
        a=json.load(f)
        print('Cached fields',list(a),list(a['rows'][0]))
    links=[url+up.urlencode({'cmd':statement,'format':'csv'}) for statement in [q,'SELECT dbo.fInFootprintEq(180,10,0) AS inside']]
    links+=['https://surveys.roe.ac.uk/ssa/TWOMPZ/','https://ssa.roe.ac.uk/TWOMPZ/']
    with ThreadPoolExecutor(3) as e:list(e.map(call,links))
