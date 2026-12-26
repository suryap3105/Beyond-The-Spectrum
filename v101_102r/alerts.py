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
    a=pd.read_csv(P.parent.parent/"v101/results/parents.csv",index_col=0)
    ids=set(a.index[a.archival])
    keep=[]
    fields="objectId jd fid ra dec sgmag1 srmag1 simag1 sgscore1 distpsnr1 distpsnr2".split()
    with zipfile.ZipFile(get()) as z:
        for key in z.namelist():
            if not key.endswith('.csv') or 'cand' not in key or '__MACOSX' in key:continue
            with z.open(key) as f:
                for q in pd.read_csv(f,usecols=fields,chunksize=25000):
                    q=q[q.objectId.isin(ids)&q.fid.isin([1,2])].copy()
                    keep.append(q)
            print(key,sum(map(len,keep)),flush=True)
    df=pd.concat(keep,ignore_index=True)[fields].sort_values(["objectId","jd","fid"]).drop_duplicates()
    assert df.jd.max()-2400000.5<=60675.
    df.to_csv(P/"context.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    print("Distinct archive objects",df.objectId.nunique())
if __name__=="__main__":main()
