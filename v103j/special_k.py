"""Separate tests of bounded inference, model mismatch and archival distance. Never read transient z in training."""
from base_k import *
def run():
    h,y,sp,ref,z,ix=setup();p=h[sp];t=y[sp];m=len(t)
    u=csv('physical');dist=csv('hosts').set_index('oid').loc[h.index]
    free=u[u.branch=='free'].set_index('oid').loc[h.index]
    host=u[u.branch=='archive'].set_index('oid').reindex(h.index)
    assert np.array_equal(host.bf.notna(),dist.available)
    obs=csv('features');obs=obs[obs.arm=='H'].set_index('oid').loc[h.index]
    def info(a):
        x=a.join(obs[['brightness','snr','span','n']]);x['sd_z']=dist.ze;x['z']=dist.z
        return x
    H=info(host);T=info(free)
    spec={'free_proxy':'lfni lv','free_bounded':'bf bv','free_errors':'bf bv bsd vsd ess','free_mismatch':'penalty excess','free_bound_mismatch':'bf bv penalty excess bsd vsd','free_ess':'bf bv',
          'host_z':'z sd_z','host_apparent':'brightness snr span n','host_absolute':'M Merr','host_proxy':'lfni lv','host_bounded':'bf bv','host_mismatch':'penalty excess','host_errors':'bf bv bsd vsd penalty excess','host_spec':'M Merr','host_photo':'M Merr','host_ess':'bf bv','host_noz':'lfni lv'}
    out={};rows=[];slices=[];valid=ix['H']>=0
    for k in range(5):
        tr,ca,th,te=roles(h,k);test=p.index.isin(h.index[te])&valid;cal=p.index.isin(h.index[ca])&valid
        prob=z['p'+str(k)][ix['H']];cut=z['cut'+str(k)]
        for mode,names in spec.items():
            hostmode=mode.startswith('host')
            allow=dist.available.to_numpy().copy() if hostmode else np.ones(len(h),bool)
            a=H if hostmode and mode!='host_noz' else T
            if mode=='host_spec':allow&=~dist.source.eq('SDSS_photo').to_numpy()
            if mode=='host_photo':allow&=dist.source.eq('SDSS_photo').to_numpy()
            if mode.endswith('ess'):allow&=a.ess.ge(10).to_numpy()
            use=tr[allow[tr]];active=allow[sp]
            s=np.zeros((m,2));X=a[names.split()].to_numpy()
            assert np.isfinite(X[allow]).all()
            for c in range(2):
                j0=use[y[use]!=1-c];lab=y[j0]==2
                if min(sum(lab),sum(~lab))<4:continue
                model=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=8,max_features=1.,class_weight='balanced',random_state=713,n_jobs=1).fit(X[j0],lab)
                pr=model.predict_proba(np.vstack([X[j0],X[sp][active]]))[:,1]
                log=np.log((pr+.01)/(1.01-pr));g=log[:len(j0)]
                s[active,c]=np.clip((log[len(j0):]-g.mean())/max(.1,g.std()),-3,3)
            beta=adjust(prob,s,t,cal)
            record(out,mode,m,test,apply(prob[test],s[test],beta,cut))
            rows.append(dict(fold=k,mode=mode,coef=beta,train=len(use),ibc=sum(y[use]==2),active=sum(active&test),active_ibc=sum(active&test&(t==2))))
        assert not dist.live.any()
        record(out,'verified_receipt_only',m,test,decide(prob[test],cut))
    ctrl=np.load(J/'pred.npz')['H__base'];np.testing.assert_allclose(out['verified_receipt_only'],ctrl,equal_nan=True)
    for key,b in out.items():
        if key.startswith('host'):
            absent=~dist.available.to_numpy()[sp];np.testing.assert_allclose(b[absent],ctrl[absent],equal_nan=True)
    table(rows,'physical_fits')
    np.savez_compressed(D/'physical_pred.npz',ids=p.index.to_numpy(str),**out)
    # Retrospective reference z only after predictions have been written.
    known=j.csv('redshift').set_index('oid').loc[h.index]
    for key in ['all','SDSS_spec','SDSS_photo','2MRS','GLADE3']:
        g=dist.available if key=='all' else dist.source==key
        for pop,sel in [('development',np.ones(len(h),bool)),('sparse',sp)]:
            mask=g&sel;valid=mask&known.z.notna();dev=abs(dist.z[valid]-known.z[valid])
            slices.append(dict(source=key,pop=pop,n=sum(mask),ibc=sum(mask&(y==2)),comparable=sum(valid),med_abs=dev.median(),gt_01=sum(dev>.01),gt_03=sum(dev>.03)))
    print(table(slices,'host_checks').to_string(index=False))
if __name__=='__main__':run()
