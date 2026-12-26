"""Secondary, after seeing receipt rates. No outcome-dependent fallback or retry."""
from timing_n import *
def run():
    lock();h,y,sp,ref,_,curves,cost=parent_data();p=h[sp];ids=p.index.to_numpy(str);m=len(ids)
    q=csv('timing');q=q[q.context=='extra']
    base=q[q.policy=='prefix'].set_index('oid').loc[ids];target=q[q.policy=='sed'].set_index('oid').loc[ids]
    g=csv('gains');g=g[(g.context=='extra')&(g.seed==186)]
    gain=g.pivot(index='oid',columns='slot',values='bits').reindex(ids).fillna(0).to_numpy()
    # First eligible opportunity each day. Evaluate its availability and delivery by band on training subjects only.
    moves=np.full((m,11),-1,int);band=np.zeros((m,10),int);ok=np.zeros_like(band,bool)
    for i,o in enumerate(ids):
        if not base.ready.iat[i]:continue
        a,_=curves[o];idx,dt=eligible(a,int(base.selected.iat[i].split()[-1]),0)
        for day in range(11):
            j=idx[(dt>=day)&((dt<day+1)|(day==10))]
            if len(j):
                moves[i,day]=j[0]
                if day<10:
                    band[i,day]=a[j[0],1];ok[i,day]=receipt(a,j[0])
    params=[];res=[]
    for k in range(5):
        tr=roles(h,k)[0];u=p.index.isin(h.index[tr])&base.ready.to_numpy()
        arrive=np.zeros((10,2));rate=arrive.copy()
        for day,b in itertools.product(range(10),range(2)):
            observed=u&(moves[:,day]>=0)&(band[:,day]==b)
            arrive[day,b]=observed.sum()/u.sum()
            rate[day,b]=(sum(observed&ok[:,day])+1)/(observed.sum()+2)
            params.append(dict(fold=k,day=day,band=b,at_risk=sum(u),arrivals=sum(observed),returned=sum(observed&ok[:,day]),p=arrive[day,b],rate=rate[day,b]))
        for i in np.flatnonzero(p.fold.to_numpy()==k):
            o=ids[i];a,_=curves[o];sel=np.fromstring(base.selected.iat[i],sep=' ',dtype=int)
            # Bellman schedule assumes independent day arrivals. Only the first opportunity per day is considered.
            # There is a zero-information last resort after day ten, with actual return judged in replay.
            policies={}
            for label in ['bellman','yield']:
                take=np.zeros((10,2),bool);value=0.
                for day in range(9,-1,-1):
                    slot=0 if day<2 else 3 if day<5 else 6
                    now=rate[day]*(gain[i,slot:slot+2] if label=='bellman' else np.ones(2))
                    take[day]=now>=value
                    value+=arrive[day]@np.maximum(now-value,0.)
                chosen=moves[i,10]
                for day in range(10):
                    if moves[i,day]>=0 and take[day,band[i,day]]:
                        chosen=moves[i,day];break
                policies[label]=chosen,value
            r=target.slot.iat[i];j=-1
            if target.attempt.iat[i]:j=int(target.selected.iat[i].split()[-1])
            elif r>=0:
                idx,dt=eligible(a,sel[-1],0);after=idx[dt>=HI[r]]
                if len(after):j=after[0]
            policies['timeout']=j,np.nan
            for name,(j,val) in policies.items():
                s=sel if j<0 else np.r_[sel,j];assert len(s)<=8 and (np.diff(s)>0).all()
                res.append(dict(oid=o,context='extra',policy=name,selected=' '.join(map(str,s)),ready=base.ready.iat[i],attempt=j>=0,success=receipt(a,j),slot=-1,
                      count=len(s)-1,seconds=cost[o][s[1:]].sum(),delay=0,elapsed=a[s[-1],0]-a[0,0],wait=a[j,0]-a[sel[-1],0] if j>=0 else np.nan,
                      prior=np.nan,update=np.nan,bits=np.nan,objective=val))
    v=table(res,'fallback');table(params,'arrivals')
    print(v.groupby('policy')[['attempt','success']].sum(),flush=True)
if __name__=='__main__':run()
