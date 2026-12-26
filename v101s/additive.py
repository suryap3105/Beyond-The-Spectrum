"""Exploratory historical sensitivity after the uniform-stream comparison. No access to later labels."""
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
    keys=['legacy','append','append_sparse','views','append_views','strict_append','strict_append_views']
    prev={k:np.empty((len(o),4)) for k in keys}
    stream={k:np.empty((len(h),4)) for k in keys}
    log=[]
    for k in range(5):
        train,ca,th,ix=T.roles(o,k)
        tr=train[E.old_ok[train]]
        ca=ca[E.old_ok[ca]];th=th[E.old_ok[th]]
        fit,_,_,test=roles(h,k)
        assert not set(h.index[fit])&set(o.index[np.r_[ca,th,ix]])
        assert not set(h.index[test])&set(o.index[np.r_[tr,ca,th]])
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
                assert set(loc[m])<=set(fit)
                fresh=loc[m]+len(o)
                train_rows=np.r_[train_rows,fresh]
                share=w[m]*.5
                w[m]*=.5
                w=np.r_[w,share];count=len(share)
                assert np.array_equal(y[j[m]],y[fresh])
            assert abs(w.sum()-original_mass)<1e-7
            clf=T.fitmodel('lgb',x,y,train_rows,w,105061+k,False)
            v=np.r_[ca,th,ix,len(o)+test]
            raw=T.forecast(clf,x[v])
            par=T.calibrate(raw,y[v],np.zeros(len(v),bool),len(ca),len(th),0)
            prev[name][ix]=E.score(raw[len(ca)+len(th):][:len(ix)],par,E.old_ok[ix])
            stream[name][test]=E.score(raw[-len(test):],par)
            log.append(dict(rotation=k,key=name,old=len(j),new=len(u),views=count,cut=par[2],original_mass=original_mass,final_mass=w.sum()))
        with np.load(E.F/f'outer{k}.npz') as b:
            assert np.allclose(prev['legacy'][ix],b['bridge_legacy'],equal_nan=True)
            assert np.allclose(stream['legacy'][test],b['legacy'],equal_nan=True)
        print('Additive rotation',k,flush=True)
    np.savez_compressed(R/'additive.npz',**{'prior_'+k:u for k,u in prev.items()},**{'observed_'+k:u for k,u in stream.items()})
    pd.DataFrame(log).to_csv(R/'additive_fits.csv',index=False)
    rows=[];bounds=[]
    for group,truth,preds,idx in [('original',E.old_y,prev,o.original.values),('legacy_sparse',E.old_y,prev,~E.old_q),
      ('sparse',E.y,stream,~E.q),('stream',E.y,stream,np.ones(len(h),bool)),('sparse_shared',E.y,stream,~E.q&h.old.values)]:
        for key in keys:rows.append(dict(group=group,key=key,**metric(truth[idx],preds[key][idx])))
        p={'uniform':preds['legacy'],**preds}
        for d in draws(truth,p,idx,group,['uniform']+keys[1:],False):
            d['reference']='legacy';bounds.append(d)
    pd.DataFrame(rows).to_csv(R/'additive_metrics.csv',index=False)
    pd.DataFrame(bounds).to_csv(R/'additive_paired.csv',index=False)
    print(pd.DataFrame(rows).query("group=='original'")[['key','AP','TP','FP','gates']].round(4).to_string(index=False))
if __name__=='__main__':main()
