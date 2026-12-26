"""Shape transfer only, fitting one nonnegative amplitude per observed band."""
from base_h import *
sys.path.insert(0,str(R/'v104g_graph'))
import templates_g as T
from numba import njit,prange,set_num_threads,config
from scipy.special import expit,logsumexp
from timing_h import observed
from analyze_h import metrics
set_num_threads(min(3,config.NUMBA_NUM_THREADS))
def external():
    data=[];ids=[];src=[]
    for archive,label in [('training','SDSS_Ia'),('supplement','ZTF_H'),('broad_data','Palomar')]:
        z=np.load(D/(archive+'.npz'))
        if archive=='supplement':admit=set(csv('supplement').query("status=='train'").id)
        elif archive=='training':admit=set(csv('acquisition').query("role=='train' and truth=='Ia'").id)
        else:admit=set(csv('broad_disposition').query("role=='train'").id)
        for k in z.files:
            if k in admit:
                a=z[k].copy();a[:,0]-=a[0,0];assert a[:,0].min()==0 and a[:,0].max()<=90+1e-6
                data.append(a);ids.append(k);src.append(label)
    return data,np.array(ids),np.array(src)
def make():
    curves,ids,src=external()
    g=T.bank();grid=T.shapes(g,np.arange(-60.,121.));m=[];v=[]
    for a in curves:
        a=a.copy()
        # Both filter amplitudes are free. Set a common numerical scale within each band.
        for j in [0,1]:
            ix=a[:,1]==j;a[ix,2:]*=100/a[ix,2].max()
        fit,_=T.fit(a,np.empty((0,3)),g,0.,-1);p=fit[1];w=T.softmax(p[:,0])
        mu=[];var=[]
        for j in [0,1]:
            amp=p[:,1+j];b=grid[:,j];avg=(w*amp)@b
            mu.append(avg);var.append(np.maximum(0,(w*(amp**2+p[:,3+j]))@(b*b)-avg*avg))
        m.append(mu);v.append(var)
    np.savez_compressed(D/'extra_templates.npz',ids=ids,source=src,m=m,v=v)
    print('Additional training templates',np.unique(src,return_counts=True),flush=True)
def normalize(m,v):
    scale=m.max(axis=2,keepdims=True)
    assert (scale>0).all() and (v>=0).all()
    return np.ascontiguousarray(m/scale,dtype='f8'),np.ascontiguousarray(v/scale**2,dtype='f8')
@njit(inline='always')
def get(a,t,b):
    u=t+60
    if u<=0:return 0.
    j=int(u)
    return a[b,j]+(u-j)*(a[b,j+1]-a[b,j])
@njit(parallel=True,cache=True)
def edges(q,c,m,v):
    z=np.empty((len(c),len(m)))
    for i in prange(len(c)):
        n=c[i];d=q[i];peak=np.ones(2);w=np.zeros(n)
        for j in range(n):
            b=int(d[j,1]);peak[b]=max(peak[b],d[j,2])
        for j in range(n):
            w[j]=1/(d[j,3]**2+(.1*peak[int(d[j,1])])**2)
        f=np.empty(n);e=np.empty(n)
        for r in range(len(m)):
            total=0.
            for dt in range(-24,25,2):
                num=np.zeros(2);den=np.zeros(2)
                for j in range(n):
                    b=int(d[j,1]);t=d[j,0]-dt;f[j]=get(m[r],t,b);e[j]=get(v[r],t,b)
                    num[b]+=w[j]*f[j]*d[j,2];den[b]+=w[j]*f[j]**2
                g=min(4*peak[0],max(0.,num[0]/(den[0]+1.e-12)))
                rr=min(4*peak[1],max(0.,num[1]/(den[1]+1.e-12)))
                loss=0.
                for j in range(n):
                    a=g if d[j,1]==0 else rr
                    u=1.+a*a*w[j]*e[j]
                    loss+=(d[j,2]-a*f[j])**2*w[j]/u+np.log(u)
                total+=np.exp(max(-200.,-.5*loss))
            z[i,r]=np.log(total/25.)
    return z
def align():
    lock();make();h,Y,sp,ref,s,curves,cost=parent_data()
    p=h[sp];vis=csv('visits')
    base=np.load(R/'v104g_graph/profiles.npz')
    assert np.array_equal(base['ids'],h.index[base['parent']])
    ext=np.load(D/'extra_templates.npz')
    assert not set(ext['ids']).intersection(h.index)
    lib=normalize(base['mean'],base['var']);add=normalize(ext['m'],ext['v'])
    for k in range(5):
        tr=roles(h,k)[0];tr=tr[~sp[tr]&(Y[tr]!=1)];ix=np.searchsorted(base['parent'],tr)
        assert np.array_equal(base['parent'][ix],tr)
        m,v=[np.concatenate((a[ix],b)) for a,b in zip(lib,add)]
        pos=np.flatnonzero(p.fold.to_numpy()==k)
        mapping={};views=[];order={}
        for arm in (GUARD,MAIN,'auto'):
            rows=vis[vis.arm==arm].set_index('oid').loc[p.index[pos]]
            seq=[]
            for oid,r in rows.iterrows():
                if not r.usable:seq.append(-1);continue
                a=curves[oid][0];d=observed(a,np.fromstring(r.selected,dtype=int,sep=' '),0,False).copy()
                d[:,0]-=d[0,0]
                key=(oid,d.tobytes())
                if key not in mapping:mapping[key]=len(views);views.append(d)
                seq.append(mapping[key])
            order[arm]=np.asarray(seq)
        q=np.zeros((len(views),7,4));c=np.array([len(d) for d in views])
        for j,d in enumerate(views):q[j,:len(d)]=d
        assert q[:,:,0].max()+24<120 and (c>=2).all()
        score=edges(q,c,m,v)
        assert np.isfinite(score).all()
        np.savez_compressed(D/f'projection{k}.npz',tr=tr,query=pos,counts=c,score=score,q=q,**order)
        print('projected',k,score.shape,flush=True)
if __name__=='__main__':align()
