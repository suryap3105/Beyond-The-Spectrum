"""Paired augmentation experiments. No extra class frequency or target tuning from external surveys."""
from shapes_h import *
from inference_f import distribution,weights,summary
def pool(s):
    a=logsumexp(s,axis=1)
    return a-np.log(s.shape[1]),np.exp(2*a-logsumexp(2*s,axis=1))
def revise(p,c,x,y):
    # G-style conditional odds shift, preserving II and the original odds under equal support.
    a,ne=pool(x);b,ns=pool(y)
    w=.5*np.minimum(1,np.minimum(ne,ns)/3)*np.minimum(1,c/4)
    tilt=w*np.clip(b-a,-2,2);v=p.copy()
    v[:,2]=(p[:,0]+p[:,2])*expit(np.log(p[:,2]/p[:,0])+tilt)
    v[:,0]=p[:,0]+p[:,2]-v[:,2]
    return v
def run():
    lock();h,Y,sp,ref=load();p=h[sp];y=Y[sp];scores=np.load(D/'timing.npz')
    add=np.load(D/'extra_templates.npz');ids=add['ids'];src=add['source'];empty=src=='_'
    assert len(np.unique(ids))==len(ids)
    z=src=='ZTF_H';iptf=src=='Palomar';controls=src=='SDSS_Ia';both=z|iptf
    assert sum(iptf)>0 and sum(z)>0 and sum(controls)>0
    replace={'internal':(empty,empty),'sdss_Ia_only':(controls,empty),'palomar':(empty,iptf),'ztf_new':(empty,z),
             'all_Ibc':(empty,both),'both_classes':(controls,both),'external_only':(controls,both)}
    for oid in ids[both]:replace['without_'+oid]=(empty,both&(ids!=oid))
    records=[];metrics_table=[];tests=[];stability=[];movements=[];out={}
    W=weights(y);dist0=distribution(y,ref[sp],W)
    for arm in (GUARD,MAIN,'auto'):
        initial=scores[arm]
        outputs={'no_update':initial}
        for k in range(5):
            e=np.load(D/f'projection{k}.npz');tr=e['tr'];idx=e['query']
            assert np.all(np.isin(tr,roles(h,k)[0])) and np.array_equal(idx,np.flatnonzero(p.fold.values==k))
            valid=e[arm]>=0;ix=idx[valid];take=e[arm][valid];score=e['score'][take]
            assert np.array_equal(valid,initial[idx,3]>=0)
            base=score[:,:len(tr)];external=score[:,len(tr):]
            a=base[:,Y[tr]==0];b=base[:,Y[tr]==2]
            old=np.load(R/f'v104c/results/forecasts/fold{k:02}.npz')
            cut=old['cutoffs'][old['keys'].tolist().index('conditional')]
            for key,(left,right) in replace.items():
                ia=np.c_[a,external[:,left]];ib=np.c_[b,external[:,right]]
                if key=='external_only':ia=external[:,left];ib=external[:,right]
                u=revise(initial[ix,:3],e['counts'][take],ia,ib)
                assert np.allclose(u.sum(1),1) and np.allclose(u[:,1],initial[ix,1])
                outputs.setdefault(key,initial.copy())[ix]=decide(u,cut)
                records.append(dict(arm=arm,key=key,fold=k,n_Ia=ia.shape[1],n_Ibc=ib.shape[1],n_test=len(ix),threshold=cut))
        cache={}
        for key,v in outputs.items():
            out[arm+'_'+key]=v
            assert np.array_equal(v[:,3]>=0,initial[:,3]>=0)
            b=outputs['internal'];good=v[:,3]>=0
            for group,sel in [('sparse',sp),('combined',np.ones(len(Y),bool))]:
                w=ref.copy();w[sp]=v
                metrics_table.append(dict(arm=arm,key=key,group=group,**metrics(Y[sel],w[sel])))
            for origin in ['ALeRCE','BTSbot']:
                use=p.source.values==origin
                stability.append(dict(arm=arm,key=key,source=origin,**metrics(y[use],v[use])))
            movements.append(dict(arm=arm,key=key,base='internal',gain=sum((v[:,3]==2)&(b[:,3]!=2)&(y==2)),
                 lost=sum((v[:,3]!=2)&(b[:,3]==2)&(y==2)),fp_gain=sum((v[:,3]==2)&(b[:,3]!=2)&(y!=2)),
                 fp_lost=sum((v[:,3]!=2)&(b[:,3]==2)&(y!=2)),mean_move=np.mean(abs(b[good,2]-v[good,2])),max_move=np.max(abs(b[good,2]-v[good,2]))))
            if not key.startswith('without'):
                cache[key]=distribution(y,v,W)
        for key,x in cache.items():
            for tag,dist in [('frozen',dist0),('no_update',cache['no_update']),('internal',cache['internal'])]:
                if key!=tag:summary(x-dist,dict(arm=arm,key=key,base=tag),tests)
        print('Completed',arm,flush=True)
    np.savez_compressed(D/'transfer.npz',ids=p.index.to_numpy(str),**out)
    table(records,'libraries');table(stability,'transfer_slices');table(movements,'transfer_changes')
    table(tests,'paired_transfer')
    df=table(metrics_table,'transfer')
    print(df.query("group=='sparse' and arm=='auto'")[['key','AP','low','TP','FP','loss_Ibc','auc_vs_Ia','macro_F1','gates']].round(5).to_string(index=False))
if __name__=='__main__':run()
