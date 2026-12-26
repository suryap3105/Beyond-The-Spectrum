"""Net changes per reservation and per delivered attempt. Descriptive on historical opportunities."""
from timing_n import *
from analyze_n import predictions
def run():
    lock();h,y,sp,ref,_,curves,cost=parent_data();p=h[sp];t=y[sp];ids=p.index.to_numpy(str)
    data0=pd.concat([csv('timing'),csv('fallback')],ignore_index=True);q=data0[data0.context=='extra']
    z={arm:v.set_index('oid').loc[ids] for arm,v in q.groupby('policy')};pred,_=predictions(ids)
    control=z['prefix'];pos=t==2;ordinary=p.subtype.isin(['SN Ib','SN Ic']).to_numpy();rows=[]
    for arm,r in z.items():
        if arm=='prefix':continue
        newnight=np.zeros(len(ids),bool);newband=np.zeros(len(ids),bool)
        for i in np.flatnonzero(r.success):
            a,_=curves[ids[i]];sel=np.fromstring(r.selected.iat[i],dtype=int,sep=' ');d=th.observed(a,sel[:-1],0,True)
            b=a[sel[-1]]
            newnight[i]=np.floor(b[0])>np.floor(d[-1,0]);newband[i]=b[1] not in d[:,1]
        for model in ['raw','compact','balanced']:
            key=model+'_extra_'+arm
            w=pred[key];base=pred[model+'_extra_prefix']
            np.testing.assert_allclose(w[~r.success],base[~r.success],atol=1.e-8,equal_nan=True)
            change=(w[:,3]==2).astype(int)-(base[:,3]==2).astype(int)
            net=sum(change[pos]);fp=sum(change[~pos]);ready=sum(r.ready);good=sum(r.success)
            rows.append(dict(key=key,reservations=ready,attempts=sum(r.attempt),delivered=good,new_night=sum(newnight),new_band=sum(newband),
                        Ibc_return=sum(pos&r.success),ordinary_return=sum(ordinary&r.success),added=sum((change==1)&pos),lost=sum((change==-1)&pos),
                        net_TP=net,net_FP=fp,net_ordinary=sum(change[ordinary]),net_TP_new_night=sum(change[pos&newnight]),
                        net_per_1000_reserved=1000*net/ready,net_per_1000_delivered=1000*net/good,
                        net_FP_per_1000_reserved=1000*fp/ready,net_FP_per_1000_delivered=1000*fp/good))
    print(table(rows,'utility').iloc[:3].to_string(index=False))
if __name__=='__main__':run()
