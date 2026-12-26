"""Restore H's archival measurements in a separate sensitivity. Compare equal-cost followups."""
from math_m import *
from base_h import parent_data
from train_k import build,matrices,SOFT
from measure_k import joint,recovery
from color_j import features
from base_k import apply
from model_j import adjust
def main():
    check();h,y,sp,ref,_,curves,cost=parent_data();p=h[sp];t=y[sp];m=len(t)
    ids=p.index.to_numpy(str)
    path=csv('visits');r={tag:q.set_index('oid').loc[ids] for tag,q in path.groupby('arm')}
    owners,views=joblib.load(D/'histories.joblib')
    base=np.load(D/'scores.npz');pred=np.load(D/'pred.npz');hist=joblib.load(J/'views.joblib')
    z=np.load(J/'frozen.npz');out={};meta=[];X=[];ptr={};aux=[];ext={}
    for tag in ('H','direct','after_first','after_same','after_opposite','d14_3','d14_4','all30','all90','H_first','H_same','H_opposite'):
        pos=[];indices=[]
        for i,o in enumerate(ids):
            a,l=curves[o];e=p.at[o,'MWEBV'];sens=tag.startswith('H_')
            u=r[tag.replace('H_','after_')].iloc[i];sel=np.fromstring(u.selected,dtype=int,sep=' ')
            assert not len(l) or np.max(l[:,0])<=0.
            if sens:
                d=hist[o]['H'];use=len(sel)==8 and a[sel[-1],4]==0 and np.isfinite(a[sel[-1],2])
                if use:d=np.vstack([d,a[sel[-1],:4]])
                if not use:indices.append(r['H'].idx.iloc[i])
                elif B.usable(d):
                    key=(o,sel[-1])
                    if key not in ptr:ptr[key]=len(X);X.append(G.vec(d,l,e)[0])
                    indices.append(len(views)+ptr[key])
                else:indices.append(-1)
            else:
                d=views[u.idx];indices.append(u.idx)
            if tag.startswith('after_'):
                first=r['direct'].iloc[i]
                assert u.selected.startswith(first.selected)
                if u.attempts==8:
                    assert len(sel)==8
                    eligible=np.arange(sel[-2]+1,sel[-1]+1);same=a[eligible,1]==a[sel[-2],1]
                    if tag=='after_same':assert same[-1] and sum(same)==1
                    if tag=='after_opposite':assert not same[-1] and sum(~same)==1
                meta.append(dict(oid=o,tag=tag,attempt=u.attempts==8,returned=u.measured>first.measured,equal210=u.attempts==8 and u.seconds==210,elapsed=u.elapsed,additional_delay=u.elapsed-first.elapsed))
            pos.append(dict(oid=o,arm=tag,**features(d,e),**joint(d,e)))
        ext[tag]=np.array(indices);aux+=pos
        print('features',tag,flush=True)
    mat=matrices(h,sp).iloc[:4*len(h)]
    a=pd.concat([mat,recovery(pd.DataFrame(aux))],ignore_index=True)
    fits=[]
    for k in range(5):
        tr,ca,th,te=roles(h,k);cal=p.index.isin(h.index[ca]);test=p.fold.to_numpy()==k
        q=base['p'+str(k)]
        if X:
            M0=np.array(X,'f');model,_=F.frozen(M0,k);q=np.vstack([q,model(M0)])
        mat=np.column_stack([build(a,y,tr,c,'compact',SOFT,True,False)[0] for c in [0,1]]).reshape(len(ext),m,2)
        for j0,(name,idx) in enumerate(ext.items()):
            pr=q[np.maximum(idx,0)];ok=np.isfinite(pr).all(1)&(idx>=0);use=test&ok
            if not j0:beta=adjust(pr,mat[j0],t,cal&ok)
            cut=z['cut'+str(k)]
            record(out,'raw_'+name,m,use,decide(pr[use],cut))
            record(out,'compact_'+name,m,use,apply(pr[use],mat[j0][use],beta,cut))
    for tag in ext:
        if tag in pred.files:np.testing.assert_allclose(out['raw_'+tag],pred[tag],equal_nan=True,atol=1.e-8)
    for tag in ['H','direct']:
        np.testing.assert_allclose(out['compact_'+tag],np.load(K/'pred.npz')[tag+'__compact'],equal_nan=True,atol=1.e-8)
    np.savez_compressed(D/'follow.npz',ids=ids,**out);table(meta,'attempts')
    print('verified H, direct, compact')
if __name__=='__main__':main()
