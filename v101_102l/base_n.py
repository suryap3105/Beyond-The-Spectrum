"""Read only sealed historical development and reference spectra."""
from templates_n import *
import itertools,io,re
MROOT=R/'v101_102k';J=R/'v101_102j';L=R/'v104j';K=R/'v103j'
sys.path.insert(0,str(MROOT))
import base_m as prev
from base_m import np,pd,B,G,V,F,load,roles,decide,joblib,MAIN,auc,ap,low,metrics,distribution,weights,summary,frontier,record,softmax,expit,ExtraTreesClassifier,average_precision_score,roc_auc_score,queue,cap,M
from scipy.special import logsumexp,ndtr,entr
from scipy.stats import qmc
def data():
    lock();return prev.data()
def table(rows,name):
    t=pd.DataFrame(rows);t.to_csv(D/(name+'.csv'),index=False);return t
def csv(name):return pd.read_csv(D/(name+'.csv'),float_precision='round_trip')
def get_views():
    owners,obs=joblib.load(MROOT/'histories.joblib')
    v=prev.csv('visits')
    return owners,obs,{k:g.set_index('oid') for k,g in v.groupby('arm')}
def get_h():
    h,y,sp,ref=data();t=joblib.load(J/'views.joblib')
    return h,y,sp,ref,[t[o]['H'] for o in h.index]
def cls(fam):return 0 if fam=='Ia' else 1 if fam=='II' else 2
def family(y,s):
    if y!=2:return ['Ia','II'][y]
    return {'SN Ib':'Ib','SN Ic':'Ic','SN Ic-BL':'IcBL'}.get(s,'other')
def uncompress(s):return gzip.decompress((S/(s+'.gz')).read_bytes())
