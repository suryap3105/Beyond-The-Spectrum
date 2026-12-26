"""V10.2C development only. Anchor every comparison to the sealed V10.2S inputs."""
from pathlib import Path
import os,sys,json,hashlib,joblib,pandas as pd,numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parent;X=ROOT/'v102s';U=X/'results'
R=P/'results';S=P/'sources'
R.mkdir(exist_ok=True);S.mkdir(exist_ok=True)
sys.path.insert(0,str(X))
from common_p import B,T,V,C,MAIN,N,A,J,metric,df,score,roles,splitcheck,GATES,evaluate
from fit_p import FIELDS,bank,summary_grid,summarize
from color_p import measured
from concurrent.futures import ThreadPoolExecutor
def dump(x,name,index=False):
    x.to_csv(R/(name+'.csv'),index=index)
def records():
    h=df(A/'joint_parents.csv')
    assert len(h)==N and h.parent.is_unique
    return h
def verify():
    C.verify(U/'design_seal.json');C.verify(U/'forecast_seal.json')
    C.verify(A/'joint_seal.json')
