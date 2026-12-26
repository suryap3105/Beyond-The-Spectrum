"""Out-of-time ZTF audit. Build the parent manifest and fetch public photometry without loading types."""
from extend_sample import sky,angle,cKDTree,BASE,HERE
from concurrent.futures import ThreadPoolExecutor
import early_fetch,pandas as pd,numpy as np,hashlib,joblib,json,gzip,sys
OUT=HERE/'automatic'
OUT.mkdir(exist_ok=True)
BTS=BASE/'oanet_0.8/data/raw/BTS.csv'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def manifest():
    b=pd.read_csv(BTS,usecols=['ZTFID','IAUID','RA','Dec','redshift','A_V'])
    b=b[b.IAUID.str.fullmatch('SN2024[a-z]+',na=False)&b.ZTFID.str.fullmatch('ZTF[0-9]{2}[a-z]{7}',na=False)].copy()
    b['parent']=b.IAUID.str[2:]
    b['oid']=b.ZTFID
    b['ra']=b.RA.map(angle)*15
    b['dec']=b.Dec.map(angle)
    b['ext0']=b.A_V*3.3/3.1
    b['ext1']=b.A_V*2.29/3.1
    z=pd.to_numeric(b.redshift,errors='coerce')
    b['z']=z.where(z.between(.0001,.5))
    source=pd.read_csv(BASE/'v10/features/cohort.csv',usecols=['parent','object_id','ra','dec','protected','ambiguous','overlaps_later']).rename(columns={'object_id':'oid'})
    other=pd.read_csv(BASE/'oanet_0.9/results/flow.csv',usecols=['parent','ra','dec'])
    used=pd.concat([other]+[pd.read_csv(HERE/name/'objects.csv',usecols=['parent','oid','ra','dec']) for name in ['early','extended']]+
        [source[source.protected|source.ambiguous|source.overlaps_later]],ignore_index=True)
    def overlap(t):
        near=cKDTree(sky(t.dropna(subset=['ra','dec']))).query(sky(b))[0]*206264.806
        return b.parent.isin(t.parent)|b.oid.isin(t.oid)|(near<10)
    b['prior_archive']=overlap(source)
    ok=~overlap(used)&~b.oid.duplicated(False)&~b.parent.duplicated(False)&(cKDTree(sky(b)).query(sky(b),k=2)[0][:,1]*206264.806>10)
    print('2024',len(b),'disjoint from fitted and assessed classifier cohorts',int(ok.sum()))
    a=b.loc[ok,['parent','oid','ext0','ext1','z','prior_archive']].set_index('parent').dropna(subset=['ext0','ext1'])
    a.to_csv(OUT/'pool.csv')
    return a
def fetch():
    a=manifest()
    early_fetch.ROOT=OUT
    covered=set()
    for path in (OUT/'alert').glob('*.csv.json'):
        covered.update(json.loads(path.read_text())['ids'])
    ids=sorted(set(a.oid)-covered)
    def batch(keys):
        try:early_fetch.fetch(keys)
        except RuntimeError:print('Switching to ALeRCE',len(keys),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(batch,[ids[i:i+40] for i in range(0,len(ids),40)]))
    covered=set()
    for path in (OUT/'alert').glob('*.csv.json'):
        covered.update(json.loads(path.read_text())['ids'])
    (OUT/'unavailable.json').write_text(json.dumps(sorted(set(a.oid)-covered)))

if __name__=='__main__':fetch()
