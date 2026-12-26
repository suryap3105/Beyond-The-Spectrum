"""Fetch true 1-D ESO science products only for exact disjoint names with 3 arcsec agreement."""
from archive_d import *
from astropy.io import fits
def run(live):
    q=df(R/'requests.csv');products=pd.read_csv(R/'reduced_candidates.csv')
    checks=[]
    for v in products.itertuples():
        p=v.obs_publisher_did.split('?')[-1]
        assert re.fullmatch('ADP[.0-9T:-]+',p)
        o=v.object_id;parent=q.at[o,'parent']
        record=dict(object_id=o,parent=parent,dp_id=p,target=v.target_name,offset=v.offset,obs_mjd=v.t_min,instrument=v.instrument_name,status='hold')
        checks.append(record)
        if re.sub(r'^(?:SN|AT)\s*','',str(v.target_name).upper()).lower()!=parent or v.offset>3 or not -30<=v.t_min-q.at[o,'discovery']<=210:continue
        url='https://dataportal.eso.org/dataPortal/file/'+p
        name='products/'+p.replace(':','_')
        try:
            raw=request(name,url,live)
            if raw[:2]==b'\x1f\x8b':raw=gzip.decompress(raw)
            with fits.open(io.BytesIO(raw),memmap=False) as hd:
                hd.verify('exception')
                z=hd[1].data
                names=z.names;print(p,names[:6],flush=True)
                w=z['WAVE'].ravel();f=z['FLUX'].ravel()
                ok=np.isfinite(w)&np.isfinite(f)
                assert ok.sum()>100 and np.ptp(w[ok])>0 and np.nanstd(f[ok])>0
                assert abs(float(hd[0].header['MJD-OBS'])-v.t_min)<.01
                record.update(url=url,n_finite=sum(ok),wave_min=w[ok].min(),wave_max=w[ok].max(),unit=hd[1].columns['WAVE'].unit,status='verified_1D')
        except (ValueError,KeyError,AssertionError,requests.RequestException,OSError,fits.verify.VerifyError) as ex:
            record['status']='review';print(str(ex)[:128],flush=True)
    a=pd.DataFrame(checks);a.to_csv(R/'products.csv',index=False)
    print(a.groupby(['status','parent']).size())
if __name__=='__main__':run('live' in sys.argv)
