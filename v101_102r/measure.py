"""Derive observer-only measurements, explicitly bounded metadata contrasts and stress inputs."""
from source import *
import joblib,warnings
from physical import joint,distances,ORDERS
from v98_features import seed
from concurrent.futures import ProcessPoolExecutor
D=json.loads((P/"design.json").read_text())
def read():
    return pd.read_csv(R/"roster.csv",index_col=0,float_precision='round_trip')
def block(ds,ebv,z,context,draws=16):
    # z=-1, dm=0 disables time dilation even under z jitter. Distance features are computed separately.
    val=np.full((len(ds),draws+1,29),np.nan)
    gr=np.full((len(ds),68),np.nan)
    ok=np.zeros(len(ds),bool)
    for i,d in enumerate(ds):
        if not B.usable(d):continue
        ok[i]=True
        gr[i]=B.summarize(d,ebv[i])
        val[i]=joint(d,-1.,0.,ebv[i],0.,seed(d[:,:2]),draws)
    obs=val[:,0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        q=np.nanquantile(val[:,1:],[.16,.84],axis=1)
    noise=(q[1]-q[0])/2
    noise[(np.isfinite(val[:,1:]).sum(1)<draws//2)|~np.isfinite(obs)]=np.nan
    dm,der,scale=distances(z)
    lum=np.column_stack([obs[:,0]-dm,obs[:,1]-dm,obs[:,3]-dm,.001*abs(der)])
    for a in [gr,obs,noise,lum,context]:assert not np.isinf(a).any()
    return dict(gr=gr.astype('f4'),shape=obs.astype('f4'),scatter=noise.astype('f4'),
                lum=lum.astype('f4'),distance=z[:,None].astype('f4'),near=context.astype('f4'),ok=ok)
def make(tag):
    h=read();ds=joblib.load(R/"curves.joblib")
    dust=h.MWEBV.to_numpy().copy();z=h.snapshot_z.to_numpy().copy()
    ctx=h[["near_gr","near_ri","near_r","offset","star_score"]].values.copy()
    if tag=="cadence":ds=[np.ascontiguousarray(B.thin(d),float) for d in ds]
    if tag=="dust":dust+=.30/3.1
    if tag=="flux":
        rng=np.random.default_rng(101209)
        for d in ds:d[:,2]+=rng.normal(size=len(d))*d[:,3]
    if tag=="day90":
        ds=[np.ascontiguousarray(d[d[:,0]<=limit],float) for d,limit in zip(ds,h["asof"])]
        z[~h.z_by90]=np.nan;ctx[~h.proxy_by90]=np.nan
    if tag=="day30":
        ds=[np.ascontiguousarray(d[d[:,0]<=min(DATE,t+30)],float) for d,t in zip(ds,h.detection)]
        z[:]=np.nan;ctx[:]=np.nan
    a=block(ds,dust,z,ctx)
    if tag=="nominal":
        assert a['ok'].all()
        with np.load(B.R/"measurements.npz") as b:
            ids=pd.Index(b['ids']).get_indexer(h.index);j=ids>=0
            assert np.allclose(a['gr'][j],b['gr'][ids[j]],atol=1.e-5,equal_nan=True)
    np.savez_compressed(R/(tag+".npz"),ids=h.index.to_numpy(str),**a)
    print(tag,"supported",sum(a['ok']),"z",sum(np.isfinite(z)),"near",sum(np.isfinite(ctx[:,0])),flush=True)
def load(tag="nominal"):
    with np.load(R/(tag+".npz")) as b:return {k:b[k] for k in b.files}
def change(a,tag):
    if tag in ["nominal","cadence","dust","flux","day30","day90"]:return load(tag)
    x={k:v.copy() for k,v in a.items()}
    if tag=="no_neighbour":x['near'][:]=np.nan
    elif tag=="no_z":x['distance'][:]=np.nan;x['lum'][:]=np.nan
    elif tag=="no_onset":
        for k in ["shape","scatter"]:x[k][:,24:]=np.nan
    elif tag in ["z_low","z_high"]:
        z=x['distance'].ravel().astype(float)+(.001 if tag=="z_high" else -.001)
        z[z<=0]=np.nan
        dm,der,_=distances(z)
        x["lum"][:,:3]=x["shape"][:,[0,1,3]]-dm[:,None]
        x["lum"][:,3]=.001*abs(der);x['distance'][:,0]=z
    else:raise KeyError(tag)
    return x
def cols(mask):
    if mask==16:return ["gr","distance"]
    if mask==17:return ["gr","lum"]
    if mask==18:return ["gr","shape","scatter","distance"]
    return ["gr"]+(["shape"] if mask&1 else [])+(["scatter"] if mask&2 else [])+(["distance","lum"] if mask&4 else [])+(["near"] if mask&8 else [])
def mat(a,k):return np.ascontiguousarray(np.column_stack([a[v] for v in cols(k)]),dtype="f4")
def main():
    tags=["nominal","cadence","flux","dust","day90","day30"]
    with ProcessPoolExecutor(3) as w:list(w.map(make,tags))
    h=read()
    x=load()
    names=[i for items in ORDERS.values() for i in items]
    rec=[]
    for key,nm in [('shape',names),('scatter',names),('distance',['catalogue_z']),('lum',['Mg','Mr','invariant','sigma_DM_proxy']),('near',['g_r','r_i','r','offset','star_score'])]:
        for i,k in enumerate(nm):
            for (truth,q),g in h[h.clean].groupby(['truth','Q_D']):
                j=h.index.get_indexer(g.index)
                rec.append(dict(block=key,feature=k,truth=truth,well=q,n=len(j),finite=np.isfinite(x[key][j,i]).sum()))
    pd.DataFrame(rec).to_csv(R/"availability.csv",index=False)
    print("Replayed inherited g/r and measured observer-frame groups",flush=True)
if __name__=="__main__":main()
