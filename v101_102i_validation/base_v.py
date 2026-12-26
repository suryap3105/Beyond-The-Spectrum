from sources_v import *
sys.path.insert(0,str(I))
import base_i as A
from base_i import np,pd,U,B,G,V,F,load,roles,decide,parent_data,joblib,MAIN,GUARD,auc,ap,low,STOP
import timing_h as TH
from acquire_h import E
from analyze_i import metrics
from inference_f import distribution,weights,summary
def table(rows,name):
    t=pd.DataFrame(rows);t.to_csv(D/(name+'.csv'),index=False);return t
def csv(name):return pd.read_csv(D/(name+'.csv'),float_precision='round_trip')
def veto(q):
    old=pd.read_csv(I/'exclusions.csv.gz')
    return A.veto(q)|B.veto(q,old)|B.veto(q.assign(parent=q.alias_list+'|'+q.parent),old)
