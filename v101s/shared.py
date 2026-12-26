"""Historical studies only. Isolate prior code paths and protect earlier evidence."""
from pathlib import Path
import json,sys,hashlib,joblib,os,datetime
import pandas as pd,numpy as np
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parent;ROOT=P.parent;PR=ROOT/'v101_102r';D=ROOT/'v101_102d'
R=P/'results';S=P/'sources';R.mkdir(exist_ok=True)
sys.path.insert(0,str(PR))
import train as T
from train import B,C,V
from assess import metric
from score102 import ranks
from prospective import GATES,evaluate
from v8_fetch import family
from source import mjd
def df(path):return pd.read_csv(path,index_col=0,float_precision='round_trip',low_memory=False)
def base():return T.read().query('clean')
def archive():return df(ROOT/'v101/results/parents.csv')
def verify_prev():
    for folder in [PR,D]:
        checked=json.loads((folder/'reproduction.json').read_text())['sha256']
        for name,checksum in checked.items():
            p=(folder if folder==PR else ROOT)/name
            if B.sha(p)!=checksum:raise ValueError('Changed earlier dependency '+str(p))
def dump_frame(f,name):
    f.to_csv(R/name,compression=dict(method='gzip',mtime=0) if name.endswith('.gz') else None)
def splitcheck(sets):
    import itertools
    if any(set(a)&set(b) for a,b in itertools.combinations(sets,2)):raise ValueError("Overlapping partitions")
def point(x):return np.where(x,1.,0.)
def cols(d):
    nights=np.unique(np.floor(d[:,0]))
    gap=np.diff(nights)
    return dict(nights=len(nights),n=len(d),ng=sum(d[:,1]==0),nr=sum(d[:,1]==1),
        balance=min(sum(d[:,1]==0),sum(d[:,1]==1))/len(d),span=np.ptp(d[:,0]),gap=np.median(gap) if len(gap) else np.nan,
        peak_mag=27.5-2.5*np.log10(d[:,2].max()),peak_snr=max(d[:,2]/d[:,3]),
        noise_depth=27.5-2.5*np.log10(5*np.median(d[:,3])),quality=V.qd(d),usable=B.usable(d))
def day(d):return (pd.to_datetime(d,utc=True,errors="coerce")-pd.Timestamp('1858-11-17',tz='UTC')).dt.total_seconds()/86400.
