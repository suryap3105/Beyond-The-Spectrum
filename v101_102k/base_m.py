"""Development only. Fixed local studies, separate public cache."""
from fetch_m import *
import io,re,itertools
L=R/'v104j';K=R/'v103j';J=R/'v101_102j'
sys.path.insert(0,str(L))
from base_l import np,pd,U,B,G,V,F,load,roles,decide,joblib,MAIN,auc,ap,low,metrics,distribution,weights,summary,frontier,record,softmax,expit,ExtraTreesClassifier,average_precision_score,roc_auc_score,queue,cap,M
import base_j as j
from acquire_j import sky,tns
from scipy.spatial import cKDTree
from astropy.coordinates import SkyCoord
def csv(name):return pd.read_csv(D/(name+'.csv'),float_precision='round_trip')
def table(rows,name):
    t=pd.DataFrame(rows);t.to_csv(D/(name+'.csv'),index=False);return t
def raw(name):return gzip.decompress((S/(name+'.gz')).read_bytes())
def viz(name):
    a=[s for s in raw(name).decode('latin1').splitlines() if s and not s.startswith('#')]
    return pd.read_csv(io.StringIO('\n'.join(a[:1]+a[3:])),sep='\t',low_memory=False)
def exclude(q):
    from base_v import veto
    r=veto(q).copy()
    for folder in [R/'v101_102i_validation',J]:
        for p in sorted(folder.glob('*exclusions.csv.gz')):
            old=pd.read_csv(p)
            r|=B.veto(q,old)|B.veto(q.assign(parent=q.alias_list+'|'+q.parent),old)
    holds=pd.read_csv(R/'v101_102i_validation/alias_holds.csv')
    words=set()
    for alias in holds.aliases:words.update(B.aliases(alias))
    r|=[bool(words&B.aliases(a,b,k)) for k,a,b in zip(q.index,q.alias_list,q.parent)]
    return np.array(r)
def data():
    lock();h,y,sp,ref=load()
    assert h.parent.nunique()==4577 and sum(sp)==1493 and sum(y[sp]==2)==83
    return h,y,sp,ref
