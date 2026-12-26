"""Retrospective false-positive cost at 60 percent recall. Uses test outcomes for description only."""
from measure_b import *
def calculate():
    p=U.read(R/'joint.npz');q=U.read(R/'heldout.npz')
    h=F.history();j=~h.quality.to_numpy();t=h.truth.to_numpy()[j]=='Ibc'
    assert np.array_equal(p['ids'],h.index) and np.array_equal(q['ids'],h.index)
    ids=np.arange(len(t));m=int(np.ceil(.6*t.sum()));cap=int(.04*sum(~t))
    rng=np.random.default_rng(102204)
    cnt=np.ones((2001,len(t)),np.int16)
    for k in range(1,len(cnt)):
        idx=np.r_[rng.choice(ids[t],sum(t)),rng.choice(ids[~t],sum(~t))]
        cnt[k]=np.bincount(idx,minlength=len(t))
    out=[];cache={}
    def values(a):
        order=np.argsort(-a,kind='stable')
        ends=np.flatnonzero(np.r_[np.diff(a[order])!=0,True])
        tp=np.cumsum(cnt[:,order]*t[order],axis=1,dtype='int16')[:,ends]
        fp=np.cumsum(cnt[:,order]*(~t[order]),axis=1,dtype='int16')[:,ends]
        cost=fp[np.arange(len(cnt)),np.argmax(tp>=m,axis=1)]
        return cost,np.max(np.where(fp[0]<=cap,tp[0],0))
    for pol in POLS:
        cost0,_=values(q[pol+'__baseline'][j,2])
        for label,data in [('historical',q),('recovered',p)]:
            for key,v in data.items():
                if not key.startswith(pol+'__'):continue
                cost,inside=values(v[j,2]);delta=cost-cost0
                lo,hi=np.quantile(delta[1:],[.025,.975])
                out.append(dict(views=label,key=key,required_tp=m,allowed_fp=cap,fp_at_60=cost[0],tp_at_4=inside,
                   delta_from_original=delta[0],lower=lo,upper=hi))
    table=pd.DataFrame(out)
    table.to_csv(R/'frontier.csv',index=False)
    print(table.nsmallest(5,'fp_at_60').to_string(index=False))
if __name__=='__main__':calculate()
