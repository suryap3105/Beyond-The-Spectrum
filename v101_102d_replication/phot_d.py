"""Identity-only follow-up. Public g/r detections, forced flux, upper limits and visit quality."""
from common_d import *
def tap(live):
    x=dload('requests');keys=sorted(x.index)
    def job(args):
        i,t=args;ids=keys[i:i+56]
        assert ids and all(re.fullmatch(ZTF,k) for k in ids)
        q=f"SELECT {F.COLS[t]} FROM ztf.{t} WHERE oid IN ("+','.join("'"+k+"'" for k in ids)+") AND fid IN (1,2) AND mjd < 61040"
        z=F.csv(q,f'parents_{t}_{i:04}',live)
        assert set(z.oid)<=set(ids) and z.fid.isin([1,2]).all() and z.mjd.lt(END).all()
        if i%560==0:print('TAP',i,t,len(z),flush=True)
        return t,len(z)
    with ThreadPoolExecutor(2) as pool:
        pieces=list(pool.map(job,[(i,t) for i in range(0,len(keys),56) for t in ['detection','non_detection','forced_photometry']]))
    print('TAP rows',sum(p[1] for p in pieces),flush=True)
def alerts(live):
    prepare()
    oids=sorted(dload('requests').index)
    cols='objectId,jd,exptime,fid,field,pid,ra,dec,isdiffpos,magpsf,sigmapsf,diffmaglim,rb,drb,candid,programid,fwhm,nbad,magzpsci'
    def query(i):
        ids=oids[i:i+36];assert all(re.fullmatch('ZTF[12][0-9][a-z]{7}',k) for k in ids)
        params={'objectId':','.join(ids),'columns':','.join('i:'+k for k in cols.split(',')),'withupperlim':True}
        a=request(f'alerts/b{i:04}',API+'objects',live,params,True,'alerts',1.)
        if i%360==0:print(i,len(a),flush=True)
        return len(a)
    with ThreadPoolExecutor(2) as w:print('Recovered public alert rows',sum(w.map(query,range(0,len(oids),36))),flush=True)

def run(live):
    check('enrollment');check('linkage')
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda fn:fn(live),[tap,alerts]))
    lock('photometry',[R/'linkage.json',P/'phot_d.py',*sorted((S/'tap').glob('*')),*sorted((S/'alerts').glob('*')),*sorted((S/'exposures').glob('*'))])
if __name__=='__main__':run('live' in sys.argv)
