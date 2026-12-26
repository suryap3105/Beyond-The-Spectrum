"""Public science data. Use released exact-name frames and never infer subtype from target names."""
from fetch_e import *
import eso_d as query,frames_d as files
from astropy.io import fits
def main(live):
    query.S=files.S=S
    fields='dp_id,date_obs,release_date,ra,dec,ra_pnt,dec_pnt,mjd_obs,exposure,instrument,dp_tech,dp_type,object,target,prog_id,ob_name,gris_path,slit_path,access_url,access_estsize'
    a=query.csv('public',f"SELECT {fields} FROM dbo.raw WHERE mjd_obs>=61041 AND mjd_obs<61375 AND instrument IN ('EFOSC','FORS2','XSHOOTER','SOXS') AND dp_cat='SCIENCE' AND dp_tech LIKE 'SPECTRUM%' AND exposure>0",live)
    x=pd.read_csv(R/'coverage.csv',index_col=0)
    x=x[x.candidate_class=='Ibc']
    logs=[];checks=[]
    for oid,b in x.iterrows():
        pattern='(?:'+b.parent+'|'+oid.lower()+')(?![a-z0-9])'
        d=a[(a.object.fillna('')+' '+a.target.fillna('')+' '+a.ob_name.fillna('')).str.lower().str.contains(pattern)]
        for row in d.itertuples():
            sep=np.hypot((row.ra-b.ra)*np.cos(np.deg2rad(b.dec)),row.dec-b.dec)*3600
            released=pd.to_datetime(row.release_date,utc=True)<pd.Timestamp('2026-12-17',tz='UTC')
            state='unreleased' if not released else 'hold'
            if released and sep<=60 and 0<=row.mjd_obs-b.trigger<=180:
                try:
                    v=files.get(row,live);checks.append(dict(object_id=oid,parent=b.parent,**v));state='verified'
                except (requests.RequestException,OSError,AssertionError,ValueError,fits.verify.VerifyError) as e:
                    print(str(e)[:115]);state='review'
            logs.append([oid,b.parent,row.dp_id,row.object,row.instrument,row.mjd_obs,sep,row.release_date,state,row.access_url])
    w=pd.DataFrame(logs,columns=['object_id','parent','dp_id','name','instrument','mjd','sep','release','status','url'])
    w.to_csv(R/'eso_ledger.csv',index=False);pd.DataFrame(checks if checks else {'object_id':[],'dp_id':[]}).to_csv(R/'frame_checks.csv',index=False)
    print(w.groupby(['parent','status']).size(),flush=True)
if __name__=='__main__':main('live' in sys.argv)
