"""H0 setup. One non-study field for public galaxy schema and response flags."""
from urllib.request import urlopen
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
sql="""SELECT t.idx,p.objID AS galaxy,p.ra,p.dec,p.petroRad_r AS radius,p.g,p.r,p.i,p.err_g,p.err_r,p.err_i,p.extinction_g AS ag,p.extinction_r AS ar,p.extinction_i AS ai,p.fracDev_r AS frac,p.expAB_r AS expab,p.expPhi_r AS exppa,p.deVAB_r AS devab,p.deVPhi_r AS devpa,ph.z AS pz,ph.zErr AS pe,ph.nnCount AS nn,ph.photoErrorClass AS pc,s.z AS sz,s.zErr AS se,s.zWarning AS zw,s.class AS kind,s.specObjID AS specid,s.mjd AS specmjd
FROM (VALUES {values}) AS t(idx,ra,dec)
OUTER APPLY (SELECT p.* FROM dbo.fGetNearbyObjEq(t.ra,t.dec,0.75) n JOIN PhotoObjAll p ON n.objID=p.objID WHERE p.type=3 AND p.clean=1 AND p.mode=1 AND p.r BETWEEN 8 AND 24) p
LEFT JOIN Photoz ph ON ph.objID=p.objID
LEFT JOIN SpecObj s ON s.bestobjid=p.objid"""
base='https://skyserver.sdss.org/dr14/SkyServerWS/SearchTools/SqlSearch?'
def check(url):
    try:
        with urlopen(url,timeout=55) as f:
            d=f.read(15000).decode('utf8','ignore')
            if 'vizier' in url: print([v.strip()[:90] for v in d.splitlines() if v.startswith(('#Column','#INFO\tpublication_date'))])
            else:print(f.status,len(d),d[:520])
    except Exception as exc:print(str(exc)[:140])
if __name__=='__main__':
    links=['https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/ApJS/199/26/table3&-out.max=1&-out.all',
           base+urlencode(dict(cmd=sql.format(values='(0,180.0000000,10.0000000),(1,135.0000000,-65.0000000)'),format='csv')),
           base+urlencode(dict(cmd='SELECT t.idx,dbo.fInFootprintEq(t.ra,t.dec,0.0) as covered FROM (VALUES (0,180.0,10.0),(1,135.0,-65.0)) as t(idx,ra,dec)',format='csv'))]
    with ThreadPoolExecutor(3) as w:list(w.map(check,links))
