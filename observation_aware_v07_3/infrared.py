"""IRSA science and reference cutout analysis."""
from core import *
from astropy.io import fits
from astropy.wcs import WCS

def ztf(out):
    from astropy.table import Table
    import warnings
    files=[]
    for file in ['requests','more','history','alternatives','ztf','retry']:
        for x in load(S/(file+'.json')):
            if x['status']=='RETAINED':need(sha(S/x['name'])==x['sha256'],'download hash')
            files.append(dict(batch=file,name=x['name'],utc=x['utc'],url=x['url'],status=x['status'],sha256=x.get('sha256','')))
    table(out/'archives/requests.csv',files)
    cat=[];indices=[];refs=[];diff=[];log=rows(A/'queue.csv')
    for v in log:
        n=v['name'];coord=coords(v['ra'],v['dec'])
        for x in rows(S/(n+'_ztf.csv')):
            cat.append(dict(name=n,**x,arcsec=sep(coord,coords(x['ra'],x['dec'])),in_window=-20<=float(x['mjd'])-TARGETS[n]<=60,fit_weight=0))
        for x in Table.read(S/(n+'_ztf_ref.tbl'),format='ascii.ipac'):
            refs.append(dict(name=n,**{k:str(x[k]) for k in ['field','ccdid','qid','filtercode','rfid','nframes','startobsdate','endobsdate']},cutout_hash=''))
        for p in sorted((S/'ztf').glob(n+'*refimg.fits')):
            im,h=fits.getdata(p,header=True)
            matched=[q for q in refs if q['name']==n and int(q['rfid'])==h.get('DBRFID')]
            if matched:matched[0]['cutout_hash']=sha(p)
            else:
                _,_,field,b,ccd,quad,_=p.stem.split('_')
                refs.append(dict(name=n,field=str(int(field)),ccdid=str(int(ccd[1:])),qid=quad[1:],filtercode=b,
                    rfid=str(h['DBRFID']),nframes='',startobsdate='',endobsdate='',cutout_hash=sha(p)))
        tab=Table.read(S/(n+'_science.tbl'),format='ascii.ipac')
        for x in tab:
            y={k:str(x[k]) for k in tab.colnames}
            possible=[q['rfid'] for q in refs if q['name']==n and all(q[k]==y[k] for k in ('field','ccdid','qid','filtercode'))]
            paths=list((S/'ztf').glob(n+'_ztf_'+y['filefracday']+'_*_scimrefdiffimg.fits.fz'))
            rec=dict(name=n,**y,possible_ref=possible,verified_reference='',sha256='',status='NO_PIXELS')
            if paths:
                p,=paths
                im,h=fits.getdata(p,header=True)
                need(int(x['expid'])==h['EXPID'] and abs(h['OBSJD']-float(x['obsjd']))<1e-5,'image mismatch')
                im=im.astype(float)
                wc=WCS(h).celestial
                u,vv=wc.all_world2pix(*coord,0)
                yy,xx=np.indices(im.shape);dist=np.hypot(xx-u,yy-vv)
                sky=im[(dist>=8)&(dist<18)&np.isfinite(im)]
                sigma=1.4826*np.median(abs(sky-np.median(sky))) if len(sky)>40 else 0
                region=(dist<=5)&np.isfinite(im)
                rec.update(sha256=sha(p),status='EDGE_OR_BAD_SKY')
                if region.sum()>=68 and sigma>0 and float(x['seeing'])>0 and min(u,vv,im.shape[1]-1-u,im.shape[0]-1-vv)>6:
                    width=float(x['seeing'])/(2.355*3600*math.sqrt(abs(np.linalg.det(wc.pixel_scale_matrix))))
                    # Approximate signed matched filter on pixels. Flux remains in cutout counts.
                    g=np.exp(-.5*(dist[region]/width)**2)
                    g/=g.sum()
                    X=np.column_stack([g,np.ones(len(g))])
                    w=np.linalg.pinv(X)[0]
                    amp=w@im[region];se=sigma*np.linalg.norm(w)
                    rec.update(status='PIXEL_DIAGNOSTIC' if int(x['infobits'])==0 else 'FLAGGED')
                    diff.append(dict(name=n,expid=y['expid'],mjd_coordinate=float(x['obsjd'])-2400000.5,band=y['filtercode'],
                        counts=amp,white_noise_sigma=se,ratio=amp/se,zp=h.get('MAGZP'),status=rec['status'],time_scale='unverified',fit_weight=0))
            indices.append(rec)
    table(out/'archives/ztf_catalogue.csv',cat);table(out/'archives/ztf_references.csv',refs)
    table(out/'archives/ztf_products.csv',indices);table(out/'archives/ztf_signed_screen.csv',diff)
