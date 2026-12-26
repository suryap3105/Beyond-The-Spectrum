"""Admission evidence and deterministic public control sampling. Historical data only."""
from pathlib import Path
import pandas as pd, numpy as np, sys, json, gzip, hashlib, time, requests
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
S=P/"sources";R=P/"results";ROOT=P.parent
sys.path.insert(0,str(ROOT/"v105"))
from base105 import B,C,V,A
DATE=B.DATE
def mjd(date):return (pd.to_datetime(date,utc=True)-pd.Timestamp("1858-11-17",tz="UTC")).total_seconds()/86400.
def history():
    h=pd.read_csv(B.R/"parents.csv",index_col=0,float_precision="round_trip")
    old=pd.read_csv(B.S/"v97.csv",index_col=0).query("sample=='temporal'").copy()
    old['aliases']=old.index+'|'+old.parent.fillna('')+'|'+old.IAUID.fillna('')
    h['aliases']=h.index+'|'+h.parent
    return h,old
def evidence(frame):
    log=json.loads((S/'records.json').read_text())
    for k,v in log.items():
        assert B.sha(S/k)==v["sha256"] and mjd(v["commit_time"])<=DATE
    w=pd.read_csv(S/'wise.csv',skipinitialspace=True,low_memory=False)
    w['parent']=w['IAU name'].str.replace(r'^(SN|AT)\s*','',regex=True)
    w=w[(w.Public=='Y')&(w['Spec. type']=='Object')].copy()
    w=w.rename(columns={'Obj. RA':'ra','Obj. DEC':'dec','Obj. Type':'label'})
    w['created']=pd.to_datetime(w['Creation date'],utc=True,errors='coerce')
    snapshot=log['wise.csv']['commit_time']
    w=w[(w.created<=pd.Timestamp(snapshot))&w['Spec. ID'].notna()]
    z=w.merge(frame.reset_index()[['object_id','parent','subtype','ra','dec']],on="parent",suffixes=("", "_ref"))
    z['arcsec']=np.linalg.norm(B.sky(z)-B.sky(z.assign(ra=z.ra_ref,dec=z.dec_ref)),axis=1)*206264.806
    z['ok']=z.arcsec.le(3)&z.label.replace(B.CONTROL).eq(z.subtype.replace(B.CONTROL))
    z=z.sort_values(["created","Spec. ID"])
    out=pd.DataFrame(index=frame.index)
    first=z[z.ok].drop_duplicates("object_id").set_index('object_id')
    out['spectrum']=first['Spec. ID']
    out['spectrum_record']=first.created
    out['sep']=first.arcsec
    out['conflict']=out.index.isin(z.loc[~z.ok,'object_id'])
    out['wise']=out.spectrum.notna()
    out['evidence_mjd']=np.where(out.wise,mjd(snapshot),np.nan)
    out['snapshot_z']=pd.to_numeric(first.Redshift,errors="coerce")
    out['z_bound']=out.evidence_mjd.where(out.snapshot_z.gt(0))
    for name in ['training','tests']:
        sp=pd.read_csv(S/(name+'.csv'),index_col=0)
        assert sp.index.is_unique
        lab=sp.iloc[:,0].replace(B.CONTROL).reindex(frame.index)
        ok=lab.eq(frame.subtype.replace(B.CONTROL))
        out[name]=ok
        out['conflict']|=lab.notna()&~ok
        date=mjd(log[name+'.csv']['commit_time'])
        out.loc[ok&out.evidence_mjd.isna(),'evidence_mjd']=date
        use=ok&out.z_bound.isna()&sp.Z.reindex(frame.index).gt(0)
        out.loc[use,'snapshot_z']=sp.Z.reindex(frame.index)[use]
        out.loc[use,'z_bound']=date
    # Only a matching public release establishes the March 2024 redshift bound.
    spec=B.V/"inputs"/"dataset_spec_pruned.csv"
    assert hashlib.md5(spec.read_bytes()).hexdigest()=="00167acfab4c77926e7e9334c0b1be3f"
    sp=pd.read_csv(spec,index_col=0).reindex(frame.index)
    sep=np.linalg.norm(B.sky(frame)-B.sky(sp.rename(columns={'RA':'ra','DEC':'dec'})),axis=1)*206264.806
    ok=sp.CLASS.eq(frame.subtype.replace(B.CONTROL))&(sep<=3)&sp.Z.gt(0)
    out.loc[ok,'snapshot_z']=sp.Z[ok]
    out.loc[ok,'z_bound']=mjd("2024-03-15")
    out['published_z']=ok
    out['snapshot_z']=out.snapshot_z.where(out.z_bound.notna()&out.snapshot_z.gt(0))
    out['priority']=np.select([out.wise,out.training,out.tests],['spectral_catalog','training_table','archived_table'],default='no_match')
    out['qualifies_snapshot']=out.evidence_mjd.le(DATE)&~out.conflict
    return out
def select():
    h,old=history()
    b=pd.read_csv(B.S/"bts_screen.csv",index_col=0)
    h0=h[h.archival].copy()
    j=b[b.eligible].copy()
    j=j[~B.veto(j,old)&~B.veto(j,h)&~B.veto(j,B.protected())]
    assert j.parent.is_unique and j.index.is_unique
    e=evidence(pd.concat([h0,j]))
    e.to_csv(S/"evidence.csv")
    print(h0.join(e).query("date_unknown").groupby(['truth','qualifies_snapshot','priority']).size(),flush=True)
    j=j.join(e)
    j['period']=pd.to_datetime(j.peak,unit='D',origin='1858-11-17').dt.year
    j['eligible_control']=j.qualifies_snapshot&j.wise&j.truth.isin(['Ia','II'])
    j['request_probability']=0.
    j['request']=False
    rng=np.random.default_rng(101201)
    for (yr,cl),a in j[j.eligible_control].groupby(['period','truth']):
        n=min(18,len(a)) if cl=='Ia' else len(a)
        j.loc[a.index,'request_probability']=n/len(a)
        j.loc[rng.choice(a.sort_index().index,n,replace=False),'request']=True
    j.to_csv(S/"frame.csv")
    print('Eligible and requested',j.groupby('truth')[['eligible_control','request']].sum(),flush=True)
    return j
def fetch(oid):
    p=S/"alerts"/(oid+".json.gz")
    if p.exists():return 'ok'
    assert pd.Series([oid]).str.fullmatch(r'ZTF\d{2}[a-z]{7}').all()
    for k in range(2):
        try:
            url='https://api.alerce.online/ztf/v1/objects/'+oid+'/detections'
            response=requests.get(url,timeout=(8,22))
            if response.status_code in [403,404]:return str(response.status_code)
            if response.status_code==429:
                time.sleep(20);continue
            response.raise_for_status()
            raw=response.json()
            if not isinstance(raw,list):return 'invalid'
            p.write_bytes(gzip.compress(response.content,mtime=0))
            time.sleep(.6)
            return 'ok'
        except (requests.RequestException,ValueError) as ex:
            if k:return type(ex).__name__
            time.sleep(2)
    return 'limited'
if __name__=="__main__":
    j=select()
    if "--fetch" in sys.argv:
        (S/'alerts').mkdir(exist_ok=True)
        ids=j.index[j.request]
        with ThreadPoolExecutor(2) as pool:
            codes=[]
            for ans in pool.map(fetch,ids):
                codes.append(ans)
                if len(codes)%20==0:print(len(codes),pd.Series(codes).value_counts().to_dict(),flush=True)
        pd.DataFrame({'object_id':ids,'status':codes}).to_csv(S/"fetch.csv",index=False)
        print("Public controls",pd.Series(codes).value_counts().to_dict(),flush=True)
