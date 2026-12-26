from sources_j import *
sys.path.insert(0,str(PRE))
from base_v import np,pd,U,B,G,V,F,load,roles,decide,parent_data,joblib,MAIN,GUARD,auc,ap,low,STOP,TH,E,metrics,distribution,weights,summary,veto
from benchmark_j import table
def csv(k):return pd.read_csv(D/(k+'.csv'),float_precision='round_trip')
