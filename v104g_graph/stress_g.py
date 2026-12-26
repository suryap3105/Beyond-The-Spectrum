"""Score the full projection under predeclared arrival and measurement stresses. No refitting to stressed labels."""
from head_g import *
from sklearn.metrics import log_loss
def metrics(y,p):
    z=p[:,3]>=0;t=y==2;d=p[:,3]
    return dict(scored=sum(z),supported_Ibc=sum(t&z),AP=ap(t[z],p[z,2]),low=low(t[z],p[z,2]),loss=log_loss(y[z],p[z,:3]),TP=sum(t&(d==2)),FP=sum(~t&(d==2)))
def run():
    check();h,Y,sp,ref=load();y=Y[sp];n=len(y);lib=profiles()
    allout={};rows=[];domains=[]
    q=np.load(D/'queries.npz');orig=np.load(B.C/'calls.npz')
    assert np.array_equal(orig['ids'][:n],h.index[sp])
    for label in ['guard','guard_direct','ordinary','guard180','noise0','noise1']:
        noise=label.startswith('noise')
        if label=='guard':d,count,l,nl,ok=[q[key] for key in ['d','count','lim','nl','ok']]
        else:d,count,l,nl,ok=query('guard' if noise else label,50128+int(label[-1]) if noise else None)
        anchor=ref[sp].copy() if noise else orig['conditional'][list(orig['modes']).index(label),:n].copy()
        anchor[~ok,:3]=np.nan;anchor[~ok,3]=-1
        assert np.array_equal(ok,anchor[:,3]>=0)
        out=anchor.copy()
        for k in range(5):
            tr,parts=get_roles(h,k);test=parts[3][ok[parts[3]]];learn=np.load(D/f'learn{k}.npz');a=np.load(D/f'edges{k}.npz')
            if label=='guard':
                assert np.array_equal(a['idx'][-len(test):],test)
                e=a['primary'][-len(test):]
                # Pure prototype classifier transfer, excluding the whole target source or all later dates.
                tr_s=parts[0][ok[parts[0]]];train_s=np.flatnonzero(sp)[tr_s]
                record=h.classification_receipt_mjd.fillna(h.spec_record).to_numpy()
                earlier=(h.trigger.to_numpy()+90<59580)&(record<59580)
                for target in ['ALeRCE','BTSbot','later']:
                    exclude=h.source.to_numpy()==target if target!='later' else h.trigger.to_numpy()>=59580
                    train=~exclude if target!='later' else earlier
                    use=exclude[sp][test];ttrain=tr[train[tr]]
                    assert not np.isin(ttrain,np.flatnonzero(exclude)).any()
                    pr=np.bincount(Y[train_s[train[train_s]]],minlength=3)
                    if len(np.unique(Y[ttrain]))<3 or min(pr)==0:continue
                    sc,_=pool(e[use][:,train[tr]],Y[ttrain],1.)
                    scores=graph_prob(sc,pr/pr.sum())
                    for j,p in zip(test[use],scores):
                        domains.append(dict(target=target,id=h.index[sp][j],fold=k,truth=y[j],Ibc=p[2],n_library=len(ttrain),Ibc_templates=sum(Y[ttrain]==2)))
            else:
                m,v=references(lib,tr)
                e=batch(d[test],count[test],l[test],nl[test],m,v,True)[:,:,0]
            z,ess=pool(e,Y[tr],1.)
            pred=blend(anchor[test,:3],z,ess,learn['prior'],count[test])
            old=np.load(R/f'v104c/results/forecasts/fold{k:02}.npz')
            out[test]=decide(pred,float(old['cutoffs'][old['keys'].tolist().index('conditional')]))
        if label=='guard':
            np.testing.assert_allclose(np.load(D/'fixed.npz')[MAIN][sp],out,atol=1e-9,equal_nan=True)
            domain=table(domains,'blocked_scores')
            transfer=[]
            for source,t in domain.groupby('target'):
                assert t.id.is_unique
                transfer.append(dict(target=source,n=len(t),positives=sum(t.truth==2),min_refs=t.Ibc_templates.min(),
                  AP=ap(t.truth==2,t.Ibc),low=low(t.truth.to_numpy()==2,t.Ibc.to_numpy()),prior=sum(t.truth==2)/len(t)))
            print(table(transfer,'blocked').round(4).to_string(index=False),flush=True)
        for name,p in [('frozen',anchor),('projected',out)]:
            rows.append(dict(mode=label,method=name,**metrics(y,p)));allout[label+'_'+name]=p
        print(label,round(rows[-1]['AP'],4),flush=True)
        table(rows,'stress')
    np.savez_compressed(D/'stress.npz',**allout)
if __name__=='__main__':run()
