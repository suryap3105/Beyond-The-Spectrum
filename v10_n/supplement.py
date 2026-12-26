"""Same-time information controls and retaining H as a predictor (post-primary)."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from cohorts import roster,roles,joblib,K,J,P,OUT,shape,R
from physical import evidence,EXT
from inference import calibrate,class_rank,ratio_forest,matrix,centered,cutoff
from evaluate import contrast,measure


def compute_prefix(out):
    h,Y,sp,_=roster()
    history,full,limits,dense,ys,_=joblib.load(out/'observed.joblib')
    bank=np.load(out/'bank.npz')['flux'].transpose(1,2,0).copy()
    match=pd.read_csv(out/'matched.csv',index_col='oid')
    frames=[]
    for domain,pool in [('dense',dense),('yse',ys)]:
        for oid in pool:
            if domain=='dense':
                b=full[oid];c=dense[oid][1];l=limits[oid];e=h.at[oid,'MWEBV']
            else:
                b=ys[oid]['B'];c=ys[oid]['C'];l=[];e=match.at[oid,'ebv']
            a=b[b[:,0]<=c[-1,0]].copy()
            assert len(a)>=len(c) and a[-1,0]==c[-1,0]
            v=evidence(bank,a,l,e,a[0,0])[:3]
            a[:,2:]/=10**(-.4*EXT[a[:,1].astype(int),None]*e)
            frames.append(dict(oid=oid,domain=domain,nC=len(c),nB=len(b),**shape(a),
                         ll0=v[0],ll1=v[1],ll2=v[2]))
    pd.DataFrame(frames).to_csv(out/'prefix.csv',index=False,float_format='%.11g')


def extra(out):
    h,Y,sp,_=roster()
    ids=h.index[sp];y=Y[sp]
    table=pd.read_csv(out/'prefix.csv')
    raw=pd.read_csv(out/'features.csv').query("arm=='initial'").set_index('oid').loc[h.index]
    names=[c for c in raw if c!='arm' and not c.startswith(('ssl','student'))]
    a=pd.concat([raw[names],table.reindex(columns=names)],ignore_index=True)
    g=pd.read_csv(out/'hosts.csv',index_col=0).loc[h.index]
    ll=pd.read_csv(out/'likelihoods.csv').query("arm=='initial'").set_index('oid').loc[h.index]
    phys=centered(np.vstack([ll[['ell_Ia','ell_II','ell_Ibc']],table[['ll0','ll1','ll2']]])/
                  np.sqrt(np.maximum(1,a.n.values[:,None]/4))).clip(-8,8)
    visits=pd.read_csv(K/'visits.csv').query("arm=='H'").set_index('oid').loc[ids].idx
    z=np.load(K/'scores.npz')
    baseline=np.load(K/'pred.npz')['H']
    saved=np.load(out/'estimates.npz')
    arms={};log=[];prefix=np.zeros((len(table),6));fcount=np.zeros(len(table))
    branch=['H_cal','H_joint','H_fusion','guarded_host']
    all_extra=[];truth=[];scores=[]
    for k in range(5):
        tr,ca,th,te=roles(k,h)
        ca=ca[sp[ca]];th=th[sp[th]];te=te[sp[te]]
        prior=(np.bincount(Y[tr[sp[tr]]],minlength=3)+1.)/(sp[tr].sum()+3)
        seed=P['seed']+k
        x=matrix(a,names,tr)
        tree=ratio_forest(x,Y,tr,seed)
        pair,_=class_rank(np.c_[x,phys],Y,h.subtype.values,tr,seed)
        rank=centered(np.c_[-pair[:,0],-pair[:,1],np.zeros(len(pair))])
        components=[tree,phys,rank]
        probs,coef=calibrate(components,ca,Y,prior)
        np.testing.assert_allclose(probs[te],saved['joint'][te,:3],atol=2.e-6)
        take=table.domain.eq('yse')|table.oid.isin(h.index[h.fold==k])
        cut=cutoff(probs[th,2],Y[th],56/1410)
        v=probs[len(h):][take]
        prefix[take]+=np.c_[v,v[:,2],np.full(len(v),cut),np.zeros(len(v))]
        fcount[take]+=1
        train=tr[g.active.values[tr]]
        host=ratio_forest(matrix(g,['gr','ri','rmag','radius','offset','sb','z'],train),Y,train,seed)
        host*=np.where(g.active,g.confidence.fillna(0),0)[:,None]
        H=np.tile(prior,(len(h),1)); H[sp]=z['p'+str(k)][visits]
        missing=~np.isfinite(H[:,0])
        H[missing]=prior
        Hlog=centered(np.log(H.clip(1.e-10))-np.log(prior))
        hcut=np.load(J/'frozen.npz')['cut'+str(k)].item()
        protected=H[:,2]>=hcut
        np.testing.assert_array_equal(protected[te],baseline[ids.get_indexer(h.index[te]),3]==2)
        for key in branch:
            if key=='guarded_host':
                def objective(w):
                    p=softmax(np.log(probs[ca].clip(1.e-15))+w*host[ca],axis=1)
                    return -np.log(p[np.arange(len(ca)),Y[ca]].clip(1.e-15)).sum()+w*w
                wt=minimize_scalar(objective,bounds=(0,2),method='bounded').x
                b=probs[:len(h)].copy()
                active=g.active.values
                b[active]=softmax(np.log(b[active].clip(1.e-15))+wt*host[active],axis=1)
                assert np.array_equal(b[~active],probs[:len(h)][~active])
            else:
                parts=[Hlog]
                if key!='H_cal':parts+=[c[:len(h)] for c in components]
                if key=='H_fusion':parts.append(host)
                b,weights=calibrate(parts,ca,Y,prior)
                wt=weights[-1] if key=='H_fusion' else 0.
            threshold=cutoff(b[th,2],Y[th],56/1410)
            lev=np.full(len(h),threshold)
            if key=='guarded_host':lev[~active]=cut
            ix=ids.get_indexer(h.index[te])
            arms.setdefault(key,np.zeros((len(ids),6)))[ix]=np.c_[b[te],b[te,2],lev[te],np.zeros(len(te))]
            # Audit add-only rules using only non-H negatives in threshold and calibration roles.
            for policy,subset,frac in [('budget',th,44/1410),('maximum',np.r_[ca,th],0.)]:
                pool=subset[~protected[subset]]
                lim=cutoff(b[pool,2],Y[pool],frac)
                add=(b[te,2]>=lim)&~protected[te]
                all_extra.extend(dict(oid=o,model=key,rule=policy,add=u,fold=k,threshold=lim)
                           for o,u in zip(h.index[te],add))
            log.append(dict(model=key,fold=k,cut=threshold,host_weight=wt))
        print('Control rotation',k,flush=True)
    assert np.all(fcount==np.where(table.domain=='yse',5,1))
    prefix/=fcount[:,None]
    tests=np.load(out/'information.npz')
    metrics=[];paired=[]
    for name in ['dense','yse']:
        q=table.domain==name
        ii=table.oid[q].values
        assert np.array_equal(ii,tests[name+'_ids'])
        labels=(h.loc[ii,'truth'].map({'Ia':0,'II':1,'Ibc':2}).values if name=='dense'
                else pd.read_csv(out/'matched.csv',index_col='oid').loc[ii].label.values.astype(int))
        metrics.append(dict(group=name,model='prefix',**measure(labels,prefix[q])))
        for col in ['B','C']:
            paired.append(dict(group=name,a='prefix',b=col,
                **contrast(labels,prefix[q,3],tests[name+'_'+col][:,3])))
    for name,a in arms.items():
        metrics.append(dict(group='sparse',model=name,**measure(y,a)))
        ref=saved['joint'][:len(h)][sp] if name=='guarded_host' else arms['H_cal']
        if name!='H_cal':
            paired.append(dict(group='sparse',a=name,b='joint' if name=='guarded_host' else 'H_cal',
                **contrast(y,a[:,3],ref[:,3])))
    missed=set(pd.read_csv(R/'v10_m/results/remaining52.csv').oid)
    a=pd.DataFrame(all_extra)
    a.to_csv(out/'additional_calls.csv',index=False)
    change=[]
    for (model,rule),part in a.groupby(['model','rule']):
        added=part.set_index('oid').loc[ids]['add'].to_numpy(bool)
        check=ids.isin(missed)&added
        pred=(baseline[:,3]==2)|added
        change.append(dict(model=model,rule=rule,tp=sum(pred&(y==2)),fp=sum(pred&(y!=2)),new_fp=sum(added&(y!=2)),
                from52=sum(check),names=' '.join(h.loc[ids[check],'parent'])))
    pd.DataFrame(change).to_csv(out/'additional.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'controls.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'control_effects.csv',index=False)
    pd.DataFrame(log).to_csv(out/'control_fits.csv',index=False)
    np.savez_compressed(out/'controls.npz',prefix=prefix,**arms)

if __name__=='__main__':
    compute_prefix(OUT);extra(OUT)
