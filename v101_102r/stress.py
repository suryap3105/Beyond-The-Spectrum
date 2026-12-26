"""Historical stress tests and time-ordered comparison. No later sample needed."""
from assess import *
def stress():
    h=read();y=h.truth.map(B.codes).to_numpy(int)
    base=load()
    log=[];test=[]
    models={}
    for tag1 in ["nominal","cadence","dust","flux","day30","day90","no_z","no_onset","no_neighbour","z_low","z_high"]:
        a=change(base,tag1)
        allow=a["ok"]
        store={}
        for k,file in enumerate(outfiles()):
            with np.load(file) as fit:
                ix=fit["ids"];ixv=ix[allow[ix]]
                for m in [0,1,2,3,4,7,8,11,12,15,16,17,18]:
                    if (k,m) not in models:models[k,m]=joblib.load(OUT/f"model_{k}_{m}.joblib")
                    raw=forecast(models[k,m],mat(a,m)[ixv])
                    key=tag('survey',m);par=fit['params'][list(fit['names']).index(key)]
                    p,d=score(raw,h.Q_D.values[ixv],0,par)
                    block1=store.setdefault(m,np.full((len(h),4),np.nan))
                    block1[ix,3]=-1;block1[ixv]=np.column_stack([p,d])
                    if tag1=='nominal':
                        check=fit[key]
                        assert np.allclose(block1[ix],check,rtol=0,atol=1e-9)
                        test.append(dict(key=key,fold=k,checked=len(ix),maximum=abs(block1[ix]-check).max()))
        # Deterministic availability routing. Do not assume availability from the label or from the absence of a redshift.
        route=3+np.isfinite(a['distance'][:,0]).astype(int)*4+np.isfinite(a['near'][:,0]).astype(int)*8
        routed=np.full((len(h),4),np.nan)
        for m in (3,7,11,15):routed[route==m]=store[m][route==m]
        store['fallback']=routed
        for m,v in store.items():
            for group,j in groups(h).items():
                if group not in ['original','combined','sparse','original_sparse','neighbour','added']:continue
                j=j&h.clean.values
                log.append(dict(test=tag1,mask=m,group=group,**metric(y[j],v[j])))
        print('Replayed stress',tag1,flush=True)
    pd.DataFrame(test).to_csv(R/'replay.csv',index=False)
    pd.DataFrame(log).to_csv(R/'stresses.csv',index=False)
def chronological():
    h=read();a=load();y=h.truth.map(B.codes).to_numpy(int)
    rows=[]
    for cutoff in [60384,60447]:
        earlier=h.clean&h.label_available_mjd.le(cutoff)&h.last_visit.le(cutoff)
        # A previously classified parent with a late isolated visit is not a fresh discovery.
        spec=pd.to_datetime(h.spectrum_record,utc=True,errors='coerce')
        spec_mjd=(spec-pd.Timestamp('1858-11-17',tz='UTC')).dt.total_seconds()/86400
        ix=np.flatnonzero(h.clean&h.first_visit.gt(cutoff)&h.detection.gt(cutoff)&h.label_available_mjd.gt(cutoff)&~spec_mjd.le(cutoff))
        pool=np.flatnonzero(earlier&h.fold.isin([0,1,2]))
        ca=np.flatnonzero(earlier&h.fold.eq(3)&h.dated)
        th=np.flatnonzero(earlier&h.fold.eq(4)&h.dated)
        assert len(np.unique(np.r_[ix,pool,ca,th]))==len(ix)+len(pool)+len(ca)+len(th)
        for pop in ["original","dated","survey"]:
            t,w,_,_=sampling(h,pool,pop)
            for m in [0,3]:
                X=mat(a,m);models=fitmodel('lgb',X,y,t,w,105061,False)
                v=np.r_[ca,th,ix]
                raw=forecast(models,X[v])
                par=calibrate(raw,y[v],h.Q_D.values[v],len(ca),len(th),0)
                p,d=score(raw[-len(ix):],h.Q_D.values[ix],0,par)
                rows.append(dict(cutoff=cutoff,population=pop,mask=m,ntrain=len(t),train_Ibc=sum(y[t]==2),
                         ncal=len(ca),nth=len(th),threshold=par[-1],**metric(y[ix],np.column_stack([p,d]))))
    pd.DataFrame(rows).to_csv(R/"chronological.csv",index=False)
    print("Time-ordered comparisons",len(rows),flush=True)
if __name__=='__main__':
    C.verify(R/"plan.json")
    stress();chronological()
