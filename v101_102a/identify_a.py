"""Position-first independent parent screen. Preserve all holds, even if a later source resolves a label."""
from fetch_a import *
sys.path.insert(0,str(H))
import common_h as U
from linkage import protect,family,day
from scipy.spatial import cKDTree
from astropy.coordinates import SkyCoord
K=U.K;B=U.B
def df(f):return pd.read_csv(f,index_col=0,float_precision='round_trip',low_memory=False)
def tag(x):
    x=x.copy()
    x['aliases']=x.index.astype(str)+'|'+x.parent.fillna('')
    return x
def existing():
    old=[df(A/'screen.csv.gz'),df(A/'outside_screen.csv'),history(),df(ROOT/'v102c/results/external_screen.csv').join(df(ROOT/'v102c/results/external_labels.csv')[['parent']])]
    return pd.concat([tag(x[['ra','dec','parent']]) for x in old])
def exclude(z):
    z=z.copy()
    z['aliases']=z.index+'|'+z.parent
    z['old']=False;z['conflict']=False;z['unusable']=True;z['bound']=np.nan;z['early_record']=False;z['complete_followup']=False
    z=protect(z)
    known=existing()
    z['known']=B.veto(z,known)
    # A separate veto for review and dispute queues and previously used alternate release identifiers.
    bad=set()
    for f in [A/'review_queue.csv',A/'quarantine.csv',ROOT/'v101_102r/sources/training.csv',ROOT/'v101_102r/sources/tests.csv',B.V/'inputs/dataset_spec_pruned.csv']:
        d=df(f);bad.update(d.index.astype(str))
        if 'parent' in d:bad.update(d.parent.dropna().astype(str))
    z['hold']=z.index.isin(bad)|z.parent.isin(bad)
    return z
def spectral():
    p=ROOT/'v101_102r/sources';rec=json.loads((p/'records.json').read_text())['wise.csv']
    assert sha(p/'wise.csv')==rec['sha256']
    w=pd.read_csv(p/'wise.csv',skipinitialspace=True,low_memory=False)
    w['created']=day(w['Creation date']);w['observed']=pd.to_numeric(w.JD,errors='coerce')-2400000.5
    w['parent']=w['IAU name'].str.replace(r'^(?:AT|SN)\s*','',regex=True).str.lower()
    w=w[w.Public.eq('Y')&w['Spec. type'].eq('Object')&w['Spec. ID'].notna()&w.parent.str.fullmatch(r'20(?:18|19|2[0-4])[a-z]+',na=False)&w.created.le(day(pd.Series([rec['commit_time']])).iat[0])].copy()
    w['type']=w['Obj. Type'].fillna('').str.strip().replace(B.CONTROL)
    w['truth']=w.type.map(family)
    w=w.rename(columns={'Obj. RA':'ra','Obj. DEC':'dec','Internal name/s':'alias_list','Spec. ID':'spec_id','Instrument':'instrument'})
    w=w.dropna(subset=['ra','dec','observed']).sort_values(['observed','spec_id'])
    first=w.drop_duplicates('parent').set_index('parent')[['ra','dec','spec_id','type','truth','instrument','observed','created']].copy()
    first['parent']=first.index
    first['alias_list']=w.groupby('parent').alias_list.agg(lambda x:'|'.join(sorted(set(x.dropna().astype(str)))))
    first['n_types']=w.groupby('parent').type.nunique()
    dist=np.linalg.norm(B.sky(w)-B.sky(first.loc[w.parent]),axis=1)*206264.806
    first['max_sep']=w.assign(d=dist).groupby('parent').d.max()
    first['has_id']=first.alias_list.str.contains(r'ZTF[12][0-9][a-z]{7}',case=False)
    x=first[first.dec.ge(-32)&first.truth.isin(B.CL)&~first.has_id].copy()
    x.index.name='candidate'
    x=exclude(x)
    x['reason']=np.select([x.veto|x.taxonomy_hold,x.known,x.hold,(x.n_types!=1)|(x.max_sep>3),x.created.lt(x.observed),x.observed.lt(58119)],
        ['protected_or_known','previous_frame','other_hold','spectral_conflict','date_order','date_range'],default='search')
    return x
def targets():
    prepare();x=spectral();x.to_csv(R/'candidate_screen.csv')
    print(pd.crosstab(x.reason,x.truth),flush=True)
    h=x[x.reason=='search']
    print(h.groupby(h.parent.str[:4]).truth.value_counts(),flush=True)
if __name__=='__main__':targets()
