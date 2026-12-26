from fetch_i import *
import re
from collections import defaultdict
sys.path.insert(0,str(H))
import base_h as C
from base_h import np,pd,U,B,G,V,F,load,roles,decide,parent_data,joblib,MAIN,GUARD,auc,ap,low
def table(rows,name):
    t=pd.DataFrame(rows);t.to_csv(D/(name+'.csv'),index=False);return t
def csv(name):return pd.read_csv(D/(name+'.csv'),float_precision='round_trip')
def veto(v):
    from acquire_h import E
    flag=E.screen(v).to_numpy()
    for path in [R/'v101_102e/results/exclusions.csv.gz',H/'exclusions.csv.gz']:
        old=pd.read_csv(path)
        flag|=B.veto(v,old)|B.veto(v.assign(parent=v.alias_list+'|'+v.parent),old)
    return flag
STOP=61391
