"""Use pre-survey AllWISE photometry near historical positions. No labels sent."""
import csv,io,sys,hashlib,requests,gzip,time
from early_fetch import HERE,ROOT
CACHE=ROOT/'allwise'
CACHE.mkdir(exist_ok=True)
def positions():
    h={r['oid']:r for r in csv.DictReader(gzip.open(HERE.parent/'v10/inputs/host_associations.csv.gz','rt')) if r['accepted']=='True'}
    points=[]
    for i,r in enumerate(csv.DictReader(open(HERE/'precision/cohort.csv'))):
        ref=h.get(r['oid'],r)
        points.append([i,float(ref['ra']),float(ref['dec'])])
    return points

def query(a):
    points=''.join(f'<TR><TD>{i}</TD><TD>{ra:.7f}</TD><TD>{dec:.7f}</TD></TR>' for i,ra,dec in a)
    tab=('<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
         '<RESOURCE><TABLE><FIELD name="seq" datatype="int"/><FIELD name="ra" datatype="double" unit="deg"/>'
         '<FIELD name="dec" datatype="double" unit="deg"/><DATA><TABLEDATA>'+points+
         '</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>')
    sql="""SELECT t.seq, w.ra, w.dec, w.w1mpro, w.w2mpro, w.w3mpro, w.w1sigmpro, w.w2sigmpro,
        w.w3sigmpro, w.cc_flags FROM allwise_p3as_psd AS w, TAP_UPLOAD.targets AS t
        WHERE CONTAINS(POINT(w.ra,w.dec),CIRCLE(t.ra,t.dec,0.001388889))=1"""
    r=requests.post('https://irsa.ipac.caltech.edu/TAP/sync',
        data={'UPLOAD':'targets,param:table','FORMAT':'csv','QUERY':sql},
        files={'table':('targets.xml',tab,'application/x-votable+xml')},timeout=(15,110))
    if not r.ok or 'w1mpro' not in r.text.splitlines()[0].lower():raise ValueError(str(r.status_code)+' '+r.text[:480])
    from math import radians,hypot,cos
    pos={i:(x,y) for i,x,y in a}
    fp=io.StringIO()
    w=csv.writer(fp)
    w.writerow('seq angDist W1mag W2mag W3mag e_W1mag e_W2mag e_W3mag ccf'.split())
    for row in list(csv.reader(io.StringIO(r.text)))[1:]:
        if not row:continue
        j=int(row[0])
        x,y=pos[j]
        delta=hypot(((float(row[1])-x+180)%360-180)*cos(radians(y)),float(row[2])-y)*3600
        assert delta<5.1
        w.writerow([j,delta]+row[3:])
    return fp.getvalue().encode()

if __name__=='__main__':
    a=positions()
    if '--test' in sys.argv:
        raw=query(a[:20])
        print(raw[:620])
    else:
        for j in range(0,len(a),500):
            g=a[j:j+500]
            key=hashlib.sha256(repr(g).encode()).hexdigest()[:18]
            path=CACHE/(key+'.csv.gz')
            if path.exists():continue
            data=query(g)
            path.write_bytes(gzip.compress(data,mtime=0))
            print(key,j,len(data),flush=True)
            time.sleep(.5)
