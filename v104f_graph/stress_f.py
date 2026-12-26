"""Measurement and schedule stresses for the primary fit. Replace only held-out measurements, no changes to fitting, calibration or cutoff."""
from graph_f import *
sys.path.insert(0,str(ROOT/'v101_102d_replication'))
from common_d import U,B,G
def run():
    h,Y,sp,ref,x,s,pts=source();y=Y[sp];ok=s.usable.to_numpy()
    ids=h.index[sp]
    curves=joblib.load(C/'streams.joblib')
    rows=[];target=np.load(P/'pooled_oof.npz')
    q=pd.read_csv(P/'cutoffs.csv',float_precision='round_trip')
    cuts=q[(q.key==MAIN)&(q.rule=='pooled')].sort_values('fold').cut.to_numpy()
    n=len(y);base=target[MAIN][sp];all_out={}
    for label in ['guard','guard_direct','ordinary','guard180','noise0','noise1','noise2','noise3']:
        if label=='guard':m=x.copy();support=ok.copy();p=pts
        elif label.startswith('noise'):
            rng=np.random.default_rng(7191+int(label[-1]));m=np.full_like(x,np.nan);p=[];support=ok.copy()
            for j,(oid,f) in enumerate(zip(ids,pts)):
                d=f.copy();d[:,2]+=rng.normal(size=len(d))*d[:,3];p.append(d)
                support[j]=ok[j] and B.usable(d)
                if support[j]:
                    m[j],_=G.vec(d,curves[oid][1],h.MWEBV.to_numpy()[sp][j])
        else:
            _,_,_,_,m,sched,p=source(label)
            support=sched.usable.to_numpy()
        z,u=channels(x,pts);z1,u1=channels(m,p)
        out=np.full((n,4),np.nan);out[:,3]=-1
        for k in range(5):
            tr,ca,th,te=local_roles(h,sp,ok,k)
            tx=np.flatnonzero((h.fold.values[sp]==k)&support)
            assert not set(tx)&set(np.r_[tr,ca,th])
            a,b,c=z.copy(),u.copy(),x.copy()
            a[tx]=z1[tx];b[tx]=u1[tx];c[tx]=m[tx]
            net,_=inputs(a,b,c,tr,1,1,1,1,salt=k)
            v,raw=ensemble(net,y,tr,1,k)
            old=np.load(P/f'primary{k}.npz')['member']
            np.testing.assert_allclose(raw[:,ca],old[:,:len(ca)],atol=1e-12)
            coef=temperature(v,y,ca)[1]
            v=softmax(np.log(v[tx].clip(1e-10))*coef,axis=1)
            out[tx]=decide(v,cuts[k])
        if label=='guard':np.testing.assert_allclose(out,base,atol=1e-8,equal_nan=True)
        use=support&ok
        rows.append(dict(mode=label,support_gain=sum(support&~ok),support_loss=sum(~support&ok),
           common=sum(use),mean_score_shift=np.mean(np.abs(out[use,2]-base[use,2])),
           calls_lost=sum((base[:,3]==2)&(out[:,3]!=2)),calls_new=sum((base[:,3]!=2)&(out[:,3]==2)),**U.metric(y,out)))
        print(label,rows[-1]['supported'],rows[-1]['TP'],rows[-1]['FP'],round(rows[-1]['AP'],4),flush=True)
        all_out[label]=out
    save(rows,'stress');np.savez_compressed(P/'stress.npz',ids=ids.to_numpy(str),**all_out)
if __name__=='__main__':run()
