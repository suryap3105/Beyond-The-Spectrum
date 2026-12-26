"""Sensitivity to known pre-existing classifications and a bounded 90-day observation window."""
from assess import *
def main():
    C.verify(R/'plan.json')
    h=read()
    t=h.truth.map(B.codes).to_numpy(int)
    ledger=pd.read_csv(R/'timing.csv',index_col=0)
    assert np.array_equal(ledger.index,h.index)
    risk=(ledger.label_available_mjd<ledger.first_visit)|(ledger.catalogue_record_mjd<ledger.first_visit)
    first=h.clean&~risk
    print('Screened prior label or spectrum record',h.loc[h.clean&risk].groupby(['source','truth']).size().to_dict(),flush=True)
    output=[]
    details=[]
    for tag1 in ["nominal","day90"]:
        a=load(tag1)
        q=h.copy()
        q['clean']=first&a['ok']
        # Recompute quality, night count, brightness and signal without looking outside the truncated window.
        if tag1=='day90':
            ds=joblib.load(R/'curves.joblib')
            for i,d in enumerate(ds):
                d=d[d[:,0]<=h['asof'].values[i]]
                if not a['ok'][i]:continue
                oid=q.index[i]
                q.loc[oid,['Q_D','nights','peak_mag','peak_snr']]=[V.qd(d),len(np.unique(np.floor(d[:,0]))),
                      27.5-2.5*np.log10(d[:,2].max()),(d[:,2]/d[:,3]).max()]
        for pop,m in [('dated',0),('survey',0),('survey',3)]:
            X=mat(a,m);v=np.full((len(h),4),np.nan);v[:,3]=-1
            for k in range(5):
                tr,ca,th,j=roles(q,k)
                assert not risk.values[np.r_[tr,ca,th,j]].any()
                train,w,_,_=sampling(q,tr,pop)
                cl=fitmodel("lgb",X,t,train,w,105061+k,False)
                ids=np.r_[ca,th,j]
                raw=forecast(cl,X[ids])
                pars=calibrate(raw,t[ids],q.Q_D.values[ids],len(ca),len(th),0)
                p,d=score(raw[-len(j):],q.Q_D.values[j],0,pars)
                v[j]=np.column_stack([p,d])
                details.append(dict(test=tag1,population=pop,mask=m,fold=k,training=len(train),cal=len(ca),threshold=len(th),
                       held=len(j),train_Ibc=sum(t[train]==2),cut=pars[-1]))
            for name0,u in [("original",first&h.original),("all",first),("new",first&~h.dated)]:
                output.append(dict(test=tag1,population=pop,mask=m,group=name0,**metric(t[u],v[u])))
    df=pd.DataFrame(output);df.to_csv(R/"chronology_refit.csv",index=False)
    pd.DataFrame(details).to_csv(R/"chronology_roles.csv",index=False)
    print(df.query("group=='original'")[['test','population','mask','enrolled','Ibc','TP','FP','AP','low','gates']].round(4).to_string(index=False))
if __name__=='__main__':main()
