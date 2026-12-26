"""Paired sensitivity of the additive historical variants to role resampling and model seed."""
from uncertainty import *
import experiment as E
def main():
    C.verify(R/'design_seal.json');C.verify(R/'forecast_seal.json')
    E.init()
    o,h=E.old,E.h
    xo=E.old_x[:len(o)]
    x=np.vstack([xo,E.x]);y=np.r_[E.old_y,E.y]
    assert not set(h.index[~h.old])&set(o.index)
    role=df(R/'screen.csv.gz').reindex(o.index)
    time=df(PR/'results/timing.csv').reindex(o.index)
    safe=~(time.label_available_mjd.lt(time.first_visit)|time.catalogue_record_mjd.lt(time.first_visit)|role.conflict.eq(True)|role.veto.eq(True)|role.taxonomy_hold.eq(True)).values
    keys=['legacy','views','append_views','strict_append_views']
    rows=[]
    for rep in range(25):
        k=rep%5
        train,ca,th,ix=T.roles(o,k,rep)
        tr=train[E.old_ok[train]]
        ca=ca[E.old_ok[ca]];th=th[E.old_ok[th]]
        fit,_,_,test=E.bag(k,rep)
        assert not set(h.index[fit])&set(o.index[np.r_[ca,th,ix]])
        assert not set(h.index[test])&set(o.index[np.r_[tr,ca,th]])
        baseline={}
        for name in keys:
            j=tr[safe[tr]] if name.startswith('strict') else tr
            u=fit[~h.old.values[fit]] if 'append' in name else np.empty(0,int)
            if name=='append_sparse':u=u[~E.q[u]]
            eligible=h.iloc[u][['truth','year','nights','peak_mag','peak_snr','quality']].copy().rename(columns={'quality':'Q_D','year':'era'})
            add=eligible.assign(source='recovered',original=False,request_probability=1.,has_proxy=False)
            roster=pd.concat([o,add],axis=0)
            selected=np.r_[j,len(o)+np.arange(len(u))]
            keep,w,_,_=T.sampling(roster,selected,'preserve')
            assert np.array_equal(keep,selected)
            train_rows=np.r_[j,len(o)+u]
            original_mass=w.sum();count=0
            if 'views' in name:
                loc=h.index.get_indexer(o.index[j]);m=np.flatnonzero(loc>=0)
                assert set(loc[m])<=set(roles(h,k)[0])
                # A shared parent uses the multiplicity of its original draw for both views.
                assert np.array_equal(h.index[loc[m]],o.index[j[m]])
                fresh=loc[m]+len(o)
                train_rows=np.r_[train_rows,fresh]
                share=w[m]*.5
                w[m]*=.5
                w=np.r_[w,share];count=len(share)
                assert np.array_equal(y[j[m]],y[fresh])
            assert abs(w.sum()-original_mass)<1e-7
            clf=T.fitmodel('lgb',x,y,train_rows,w,105541+rep,False)
            v=np.r_[ca,th,ix,len(o)+test]
            raw=T.forecast(clf,x[v])
            par=T.calibrate(raw,y[v],np.zeros(len(v),bool),len(ca),len(th),0)
            s=E.score(raw[len(ca)+len(th):][:len(ix)],par,E.old_ok[ix])
            l=E.score(raw[-len(test):],par)
            for group,val,truth,mask in [('original',s,E.old_y[ix],o.original.values[ix]),('legacy_sparse',s,E.old_y[ix],~E.old_q[ix]),('sparse',l,E.y[test],~E.q[test])]:
                m=metric(truth[mask],val[mask])
                if name=='legacy':baseline[group]=m
                else:
                    delta={c:m[c]-baseline[group][c] for c in ['recall','TP','FP','FPR','AP','low','loss','balanced']}
                    rows.append(dict(group=group,key=name,rep=rep,**delta))
                if name=='legacy':
                    with np.load(D/f'results/fits/refit_{rep:02}.npz') as ref:
                        assert np.array_equal(ref['ids'],ix) and np.allclose(ref['gr'],s,atol=1e-9,equal_nan=True)
        if (rep+1)%5==0:print(rep+1,'additive paired refits',flush=True)
    tbl=pd.DataFrame(rows)
    tbl.to_csv(R/'additive_refits.csv',index=False)
    print(tbl[tbl.group.eq('original')].groupby('key')[['AP','recall']].agg(['median','mean',lambda v:sum(v>0)]))
if __name__=='__main__':main()
