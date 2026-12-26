"""Post hoc checks of graph-specific information and geographic heterogeneity."""
from base_g import *
from inference_f import distribution,weights,summary
def run():
    check();h,Y,sp,ref=load();y=Y[sp];part=h[sp];ok=ref[sp,3]>=0
    f=np.load(D/'fixed.npz');r=np.load(D/'repair_fixed.npz')
    a={'frozen':ref[sp],MAIN:f[MAIN][sp],'prior_only':r['prior_only'][sp],'joint_odds':r['joint_odds'][sp]}
    w=weights(y);out=[];pop={key:distribution(y,v,w) for key,v in a.items()}
    for base,key in [('prior_only',MAIN),('prior_only','joint_odds'),(MAIN,'joint_odds')]:
        summary(pop[key]-pop[base],dict(base=base,key=key),out)
    df=table(out,'specificity');print(df[df.endpoint.isin(['AP','low','loss_Ibc'])].round(5).to_string(index=False))
    v=pd.read_csv(R/'v101s/results/parents.csv',index_col=0).reindex(part.index)
    ev=pd.read_csv(B.C/'timed_events.csv');first=ev[ev['index']==0].set_index('object_id').reindex(part.index)
    field=v.field.fillna(first.field_irsa).fillna(first.field_fink).fillna(-1).to_numpy()
    sched=pd.read_csv(B.C/'schedules.csv');s=sched[sched['mode']=='guard'].set_index('object_id').loc[part.index]
    cols={'sky':np.floor(part.ra.to_numpy()/90).astype(int),'field':field.astype(int),'field_mod4':np.where(field>=0,field%4,-1).astype(int),
          'source':part.source.to_numpy(),'epoch':np.where(part.trigger.to_numpy()<59580,'early','later'),
          'color':np.where(s['repeat'],'repeated',np.where(s.paired,'pair','none'))}
    rows=[]
    for kind,values in cols.items():
        for label in np.unique(values):
            mask=values==label;sel=mask&ok;t=y==2
            for key,u in a.items():
                rows.append(dict(group=kind,level=label,key=key,total=sum(mask),scored=sum(sel),Ibc=sum(t&mask),scored_Ibc=sum(t&sel),
                   TP=sum(t&mask&(u[:,3]==2)),FP=sum(~t&mask&(u[:,3]==2)),
                   AP=ap(t[sel],u[sel,2]) if len(np.unique(t[sel]))==2 else np.nan))
    slices=table(rows,'geography')
    assert (slices.groupby(['group','key']).total.sum()==len(y)).all()
    print(slices[slices.group!='field'].pivot(index=['group','level'],columns='key',values='AP').round(4).to_string())
    # Independent ceiling check for the empirical ROC and the development targets.
    # All scores tied at the cutoff are included. This uses labels for diagnosis only.
    max_fp=int(sum(ok&(y!=2))*.02);need=int(np.ceil(.6*sum(y==2)))
    rows=[]
    for key,u in a.items():
        use=np.flatnonzero(ok);idx=use[np.argsort(-u[use,2],kind='stable')]
        end=np.r_[np.diff(u[idx,2])!=0,True]
        tp=np.cumsum(y[idx]==2)[end];fp=np.cumsum(y[idx]!=2)[end]
        count=int(max(tp[fp<=max_fp],default=0))
        assert np.isclose(count/sum(ok&(y==2)),low(y[ok]==2,u[ok,2]))
        req=int(fp[tp>=need].min())
        rows.append(dict(key=key,FP_budget=max_fp,TP_at_budget=count,target_TP=need,min_FP_at_target=req,
                  FPR_at_target=req/sum(y!=2),raw_precision_at_first_target=tp[tp>=need][0]/(tp[tp>=need][0]+req)))
    print(table(rows,'frontier').round(5).to_string(index=False))
if __name__=='__main__':run()
