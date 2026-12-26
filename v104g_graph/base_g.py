"""Follow-up graph study. Read original historical objects only, write local development outputs."""
from pathlib import Path
import sys,os,time,hashlib,json,itertools
D=Path(__file__).resolve().parent;R=D.parent;F=R/'v104f_graph'
sys.path.insert(0,str(F))
import base_f as B
from base_f import np,pd,joblib,ap,auc,low,expit,softmax,logit,digest,decide,cutoff,load,roles,local_roles
sys.path.insert(0,str(R/'v102s'))
from fit_p import bank,fit,curve
from numba import njit
def table(a,name):
    f=pd.DataFrame(a);f.to_csv(D/(name+'.csv'),index=False);return f
TAGS=['relative_color','observed_errors','template_spread','phase_average','limits','selectivity','preserve_Ia']
TRIALS=['b'+format(i,'07b') for i in range(128)]
MAIN=TRIALS[-1]
def check():assert digest(D/'design.json')==(D/'design.sha256').read_text().strip()
def samples(mode='guard'):
    h,y,sp,ref,x,s,p=B.source(mode)
    return h,y,sp,ref,x,s,p
def query(mode='guard',seed=None):
    h,y,sp,ref,x,s,pts=samples(mode)
    ev=pd.read_csv(B.C/'timed_events.csv',float_precision='round_trip')
    lab={k:v.origin.to_numpy() for k,v in ev.groupby('object_id')}
    curves=joblib.load(B.C/'streams.joblib')
    n=len(s);d=np.zeros((n,7,4));count=np.zeros(n,int);lim=np.zeros((n,8,3));nl=np.zeros(n,int);ok=s.usable.to_numpy().copy()
    rng=np.random.default_rng(seed)
    for j,(oid,a) in enumerate(s.iterrows()):
        f=pts[j].copy();start=f[0,0];dust=h.at[oid,'MWEBV'];f[:,0]-=start
        fac=10**(.4*dust*np.array([3.30,2.29]))
        if seed is not None:
            f[:,2]+=rng.normal(size=len(f))*f[:,3]
            ok[j]&=len(np.unique(np.floor(start+f[f[:,2]>=3*f[:,3],0])))>=2
        f[:,2:]*=fac[f[:,1].astype(int),None];d[j,:len(f)]=f;count[j]=len(f)
        stream,l=curves[oid];assert (l[:,0]<0).all()
        selected=np.fromstring(a.selected,sep=' ',dtype=int)
        assert len(selected)<=7 and selected[0]==0
        # Pre-discovery: most recent two per band. Post-trigger: most recent two genuine limits per band.
        # Retrieval failures are never interpreted as evidence against a bright event.
        for b in range(2):
            before=l[l[:,1]==b];before=before[np.argsort(before[:,0])][-2:]
            for t,_,flux in before:
                lim[j,nl[j]]=[t,b,flux*fac[b]];nl[j]+=1
            after=[i for i in selected if stream[i,1]==b and not np.isfinite(stream[i,2]) and lab[oid][i] in ('limit','new_limit')]
            for i in after[-2:]:
                t,_,_,m=stream[i,:4]
                lim[j,nl[j]]=[t-start,b,10**(.4*(27.5-m))*fac[b]];nl[j]+=1
        assert np.all(lim[j,:nl[j],2]>0)
    assert np.isfinite(d).all() and np.isfinite(lim).all()
    return d,count,lim,nl,ok
def get_roles(h,k):
    sp=~h.quality.to_numpy()
    tr,ca,th,te=roles(h,k)
    return tr[~sp[tr]],local_roles(h,sp,np.ones(sp.sum(),bool),k)
def basic_info():
    # Identify held-out and training roles without passing test labels to the representation builder.
    h,y,sp,ref=load()
    assert len(h)==4577 and sp.sum()==1493 and np.array_equal(sp,~h.quality)
    idx=np.unique(np.concatenate([get_roles(h,k)[0] for k in range(5)]))
    assert (~sp[idx]).all()
    return h,idx
if __name__=='__main__':
    if not (D/'design.sha256').exists():(D/'design.sha256').write_text(digest(D/'design.json')+'\n')
    check();h,idx=basic_info()
    d,count,lim,nl,ok=query()
    _,_,sp,ref=load()
    assert np.array_equal(ok,ref[sp,3]>=0)
    np.savez_compressed(D/'queries.npz',d=d,count=count,lim=lim,nl=nl,ok=ok,ids=h.index[sp].to_numpy(str))
    print('Dense library union',len(idx),'scored history',sum(ok),'upper limit evidence',sum(nl>0))
