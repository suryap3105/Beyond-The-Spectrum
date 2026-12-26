"""Preserve the frozen parent identities and previous inference API."""
import sys,json,os,joblib
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=P.parent;PRE=ROOT/'v103c'
sys.path.insert(0,str(PRE))
import core_k as K,calibrate_k as Z,report_k as Q,metrics_k as H
from core_k import np,pd,N,MAIN,B,T,C,V,E,D,U,metric,evaluate,GATES,expit,logit
from concurrent.futures import ThreadPoolExecutor
R=P/'results';F=R/'forecasts';L=R/'measurements';M=R/'models';A=PRE/'results'
NBOOT=5;NDRAW=8
MC=[f'flux{i}' for i in range(NDRAW)]
SHIFT=['shared','depth','single']
STRESS=['day30','stress',*SHIFT]
CONTROLS={'peak':'gr_peak','observer':'observer','flat':'corrected','conditional':'pair_corrected'}
REF='conditional'
def dump(x,key):pd.DataFrame(x).to_csv(R/(key+'.csv'),index=False)
def lock(key,files):
    path=R/(key+'_seal.json')
    if not path.exists():C.lock(path,files)
    print(key,C.verify(path),flush=True)
def check(key):return C.verify(R/(key+'_seal.json'))
def freeze():
    for folder in (R,L,F,M):folder.mkdir(parents=True,exist_ok=True)
    for s in ['design','fixed','special','pool','policy','split']:C.verify(A/(s+'_seal.json'))
    files=[PRE/'reproduction.json',P/'design.json',P/'common_h.py',P/'measure_h.py',D/'features.npz',A/'heldout.npz',
        A/'coverage.csv',K.A/'joint_parents.csv',K.A/'parents.csv',U/'curves.joblib',U/'limits.joblib',
        D/'external_screen.csv',D/'external.joblib',D/'external_labels.csv',A/'day30_input.npz',A/'stress_input.npz',
        *sorted((A/'scores').glob('pool*.npz')),*sorted((A/'predictions').glob('fixed*.npz'))]
    lock('design',files)
def init():
    K.init()
    assert K.h.parent.is_unique and len(set(K.ids))==len(K.ids) and len(K.ids)==N+794
    assert sum(~K.q)==1493 and sum((~K.q)&(K.y==2))==83 and sum(K.y==2)==213
def read(path):
    with np.load(path) as b:return dict(b)
def write(path,**arrays):
    temp=path.with_suffix('.part.npz')
    np.savez_compressed(temp,**arrays)
    temp.replace(path)
def markers():
    return dict(design=B.sha(R/'design_seal.json'))
