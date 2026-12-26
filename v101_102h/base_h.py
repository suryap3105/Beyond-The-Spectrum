from discover_h import D,S,sha,lock
import sys,itertools,time,json
R=D.parent
sys.path.insert(0,str(R/'v104f_graph'))
import base_f as F
from base_f import np,pd,joblib,load,roles,local_roles,ap,low,decide,auc
sys.path.insert(0,str(R/'v101_102d_replication'))
from common_d import U,B,G,V
def table(rows,name):
    t=pd.DataFrame(rows);t.to_csv(D/(name+'.csv'),index=False);return t
def csv(name):return pd.read_csv(D/(name+'.csv'),float_precision='round_trip')
GUARD='d0g5c0';MAIN='d1g5c0'
POL=['ordinary']+[f'd{d}g{g}c{c}' for d,g,c in itertools.product((0,1),(3,5,7,10),(0,1))]
def parent_data():
    h,y,sp,ref=load();oid=h.index[sp]
    a=pd.read_csv(F.C/'schedules.csv',float_precision='round_trip')
    s=a[a['mode']=='guard'].set_index('object_id').loc[oid]
    ev=pd.read_csv(F.C/'timed_events.csv',float_precision='round_trip')
    cost={o:g.sort_values('index').cost.to_numpy() for o,g in ev.groupby('object_id')}
    curves=joblib.load(F.C/'streams.joblib')
    for o in oid:
        assert len(curves[o][0])==len(cost[o])
    return h,y,sp,ref,s,curves,cost
