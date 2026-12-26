"""Public ESO raw science spectra and Phase 3 data product metadata. No classification inference."""
from archive_d import *
def csv(name,query,live):
    url='https://archive.eso.org/tap_obs/sync'
    key='eso/'+name;path=S/(key+'.gz');meta=S/(key+'.json');path.parent.mkdir(exist_ok=True)
    params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=query,MAXREC=160000)
    if meta.exists():
        m=json.loads(meta.read_text());assert m['params']==params and m['sha256']==sha(path)
        return pd.read_csv(path,low_memory=False)
    if not live:raise FileNotFoundError(path)
    for i in range(3):
        try:
            a=requests.get(url,params=params,timeout=(15,95));a.raise_for_status()
            if 'csv' not in a.headers.get('Content-Type','').lower():raise ValueError(a.text[:200])
            w=pd.read_csv(io.BytesIO(a.content),low_memory=False)
            assert len(w)<160000
            path.write_bytes(gzip.compress(a.content,mtime=0))
            meta.write_text(json.dumps(dict(url=url,params=params,n=len(w),utc=stamp(),sha256=sha(path)),indent=2))
            time.sleep(.9)
            return w
        except Exception as err:
            print(name,str(err)[:190],flush=True)
            if i==2:raise
            time.sleep(3+i*2)
def metadata(live):
    fields='dp_id,date_obs,release_date,ra,dec,ra_pnt,dec_pnt,mjd_obs,exposure,instrument,dp_tech,dp_type,object,target,prog_id,ob_name,gris_path,slit_path,access_url,access_estsize'
    u=csv('uhx',f"SELECT {fields} FROM dbo.raw WHERE instrument='EFOSC' AND mjd_obs BETWEEN 60562.29 AND 60562.32",live)
    print(u[['dp_id','dp_tech','object','mjd_obs','ra','dec','exposure','release_date','access_url']].to_string(index=False),flush=True)
    for name,start,end in [('2024',60310,60675),('2025',60675,61040),('early26',61040,61130)]:
        t=csv('obs'+name,f"SELECT {fields} FROM dbo.raw WHERE mjd_obs>={start} AND mjd_obs<{end} AND instrument IN ('EFOSC','FORS2','XSHOOTER','SOXS') AND dp_cat='SCIENCE' AND dp_tech LIKE 'SPECTRUM%' AND exposure>0",live)
        print(name,len(t),t.instrument.value_counts().to_dict(),flush=True)
    z=csv('reduced',"SELECT obs_publisher_did,obs_id,target_name,s_ra,s_dec,t_min,t_max,t_exptime,instrument_name,obs_collection,access_url,access_format FROM ivoa.ObsCore WHERE dataproduct_type='spectrum' AND t_min >= 60310 AND t_min < 61130 AND instrument_name IN ('EFOSC','EFOSC2','FORS2','XSHOOTER','SOXS')",live)
    print('Reduced',len(z),z.instrument_name.value_counts().to_dict(),flush=True)
if __name__=='__main__':metadata('live' in sys.argv)
