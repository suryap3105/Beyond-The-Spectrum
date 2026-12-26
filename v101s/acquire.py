"""Catalogue context carried on public ZTF alerts. Use no downstream BTSbot labels or partitions."""
from pathlib import Path
import hashlib,requests,zipfile,pandas as pd,numpy as np,io
P=Path(__file__).resolve().parent/"sources"
P.mkdir(exist_ok=True)
N=209653836
checksum="6412a62451d2f3df3f90589e685e06c1"
def get():
    for url in ["https://zenodo.org/api/records/10839691/files/metadata_v10.zip/content",
                "https://zenodo.org/records/10839691/files/metadata_v10.zip?download=1"]:
        try:
            data=io.BytesIO()
            with requests.get(url,timeout=(15,85),stream=True) as r:
                r.raise_for_status()
                for chunk in r.iter_content(1024*1024):
                    data.write(chunk)
                    if data.tell()%(50*1024*1024)==0:print('Read bytes',data.tell(),flush=True)
            if data.tell()==N and hashlib.md5(data.getbuffer()).hexdigest()==checksum:return data
        except requests.RequestException as e:print(str(e)[:100],flush=True)
    raise ValueError("No checksum-matched BTSbot metadata")

def main():
    a=P/'btsbot_alerts.csv.gz'
    if a.exists():print('Already cached');return
    source=get()
    print('MD5 verified',checksum)
    fields='objectId jd fid ra dec candid pid field rcid magpsf sigmapsf diffmaglim isdiffpos rb drb jdstarthist jdendhist ndethist programid nbad distnr chipsf fwhm'.split()
    keep=[]
    with zipfile.ZipFile(source) as z:
        print(z.namelist()[:14])
        for name in z.namelist():
            if not name.endswith('.csv') or 'cand' not in name or '__MACOSX' in name:continue
            with z.open(name) as f:
                columns=pd.read_csv(f,nrows=0).columns
                print(name,list(columns)[:60])
            with z.open(name) as f:
                for df in pd.read_csv(f,usecols=[k for k in fields if k in columns],chunksize=40000,dtype={'candid':str,'pid':str}):
                    keep.append(df[df.objectId.str.fullmatch('ZTF[0-9]{2}[a-z]{7}',na=False)&df.fid.isin([1,2])&(df.jd<2460675.5)])
    d=pd.concat(keep,ignore_index=True).drop_duplicates().sort_values(['objectId','jd','fid'])
    print('Rows, parents',len(d),d.objectId.nunique(),'range',d.jd.min(),d.jd.max(),flush=True)
    d.to_csv(a,index=False,compression={'method':'gzip','mtime':0,'compresslevel':2})
    (P/'btsbot.sha256').write_text(hashlib.sha256(a.read_bytes()).hexdigest())
if __name__=='__main__':main()
