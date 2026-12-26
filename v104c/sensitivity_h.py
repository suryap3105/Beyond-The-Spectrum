"""Post-design diagnostics. Inner parent instability, fallback sensitivity and development-only evidence."""
from common_h import *
from predict_h import VARY,raw3,decide
def perform(b,rep):
    ix=b['ix'];ca=b['cal_pos'];th=np.searchsorted(b['pos'],b['th']);sel=b['ix_pos']
    test=sel[~K.q[ix]];truth=K.y[b['pos'][test]]==2
    y=K.y[b['ca']];z=K.y[b['th']]
    masks=b['mc_ok'];fail=~masks.all(0)
    def resample(rng,t):return np.concatenate([rng.choice(j,len(j)) for c in range(3) for j in [np.flatnonzero(t==c)]])
    rows=[];delta=[]
    for h in VARY:
        bank=b['bank_'+h]
        cross=bank[1:,1:].mean((0,1))
        n=masks.sum(0)
        observed=(bank[1:,1:].mean(0)*masks[:,:,None]).sum(0)/np.maximum(1,n[:,None])
        observed[n==0]=bank[1:,0,n==0].mean(0)
        for key,probs in [(h,bank[0,0]),(h+'_cross',cross),(h+'_available',observed)]:
            raw=raw3(probs)
            def recal(j):
                w=T.fitcal(raw[ca[j]],y[j],np.ones(len(j),bool),0,2)
                return T.predict(raw,0,2,w)
            base=recal(np.arange(len(ca)))
            cut=Z.operating(z,base[th,2])['cut']
            original=decide(base[sel],cut)
            if key.endswith('available'):
                parent=b['values'][b['keys'].tolist().index(h+'_cross')]
                for group,g in [('sparse',~K.q[ix]),('combined',np.ones(len(ix),bool))]:
                    t=K.y[ix][g]
                    for label,v in [('original',parent),('available',original),('strict',parent.copy())]:
                        if label=='strict':
                            v[fail[sel],:3]=np.nan;v[fail[sel],3]=-1
                        changed=v[g,3]!=parent[g,3]
                        delta.append(dict(rep=rep,key=h,method=label,group=group,affected=fail[sel[g]].sum(),
                            changed=sum(changed),changed_ibc=sum(changed&(t==2)),**metric(t,v[g])))
                continue
            np.testing.assert_allclose(original,b['values'][b['keys'].tolist().index(key)],atol=1.e-9,rtol=0)
            call=base[test,2]>=cut
            rng=np.random.default_rng(104931+rep)
            for i in range(200):
                j=resample(rng,y);k=resample(rng,z);new=recal(j)
                for label,p,ii in [('calibration',new,np.arange(len(z))),('cutoff',base,k),('joint',new,k)]:
                    c=Z.operating(z[ii],p[th[ii],2])['cut']
                    decision=p[test,2]>=c
                    rows.append(dict(rep=rep,key=key,draw=i,mode=label,failed=c>1,n=len(test),Ibc=sum(truth),TP=sum(decision&truth),
                        FP=sum(decision&~truth),changed=sum(call!=decision),changed_ibc=sum((call!=decision)&truth)))
    return rows,delta
def run():
    init();check('forecast')
    rows=[];extra=[]
    for k in range(5):
        f,q=perform(read(F/f'fold{k:02}.npz'),k)
        rows.extend(f);extra.extend(q)
    dump(extra,'fallback')
    d=pd.DataFrame(rows);assert len(d)==12000
    dump(d,'inner_draws')
    out=[]
    for (key,label),g in d.groupby(['key','mode']):
        out.append(dict(key=key,mode=label,draws=len(g),infeasible=g.failed.mean(),flip=g.changed.sum()/g.n.sum(),
            flip_ibc=g.changed_ibc.sum()/g.Ibc.sum(),recall=g.TP.sum()/g.Ibc.sum(),FPR=g.FP.sum()/(g.n-g.Ibc).sum()))
    dump(out,'instability')
    evidence=[]
    for group,j in K.group_masks().items():
        h=K.h[j]
        evidence.append(dict(group=group,enrolled=len(h),Ibc=sum(h.truth=='Ibc'),spectral_obs=h.spec_obs.notna().sum(),
            recorded_classification_receipt=h.classification_receipt_mjd.notna().sum(),eligible_V11=0,
            reason='Previously used for historical development'))
    dump(evidence,'evidence')
    print('Verified 12000 resampled cutoff, calibration and joint checks')
if __name__=='__main__':run()
