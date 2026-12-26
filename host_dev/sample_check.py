from host import *
from a_results import K,B,SEED
def main():
    a,h=setup('sample_check.py','SAMPLE_CHECK.md')
    for folder in ['a_input','a_cv','a_spp','a_svi']:confirmed(folder)
    for folder in ['host_results','leak','host_scores']:checked(folder)
    s=np.load(D/'a_svi/params.npy')
    finite=np.isfinite(s).all(axis=(1,2))
    valid=finite&(np.min(s[:,1],axis=1)>0)
    y=families(a)
    cuts=pd.read_csv(D/'a_spp/cut_audit.csv')
    sources=pd.read_parquet(D/'leak/host_features.parquet')
    archive=pd.read_csv(D/'a_cv/frozen.csv')
    support=pd.read_csv(D/'a_cv/support.csv').supported
    changes=np.r_[np.zeros(924,bool),archive.n.to_numpy()!=a.visits[924:].to_numpy()]
    ibc=y.eq(1)
    rows=[];median=[]
    eligible=pd.read_csv(D/'a_input/roster.csv').actual_train
    for group,mask in [('all',a.idx>=0),('train_frame',a.idx<924),('actual_train',eligible),('comparison',a.idx>=924),('SP_single_band',cuts.blue.eq(0)|cuts.red.eq(0))]:
        n=int(mask.sum())
        for k,v in [('finite',finite),('positive_scales',valid),('singles',cuts.blue.eq(0)|cuts.red.eq(0)),('physical',support),('ibc',ibc),
                    ('calendar_changed',changes),('calendar_capped',a.calendar_capped),('dated',sources.dated_z.notna()),
                    ('ps1_only',sources.method.eq('PS1_STRM')),('distance',sources.redshift.notna()),('no_distance',sources.redshift.isna()),
                    ('chi2_finite',np.isfinite(cuts.chi2)),('chi2_gt_1.2',cuts.chi2>1.2)]:
            x=int((mask&v).sum())
            rows.append([group,k,n,x,*wil(x,n)])
        rng=np.random.default_rng(SEED)
        z=cuts.chi2[mask&np.isfinite(cuts.chi2)].to_numpy()
        draws=np.array([np.median(rng.choice(z,(100,len(z)),replace=True),axis=1) for _ in range(20)])
        median.append([group,len(z),np.median(z),*np.quantile(draws,[.025,.975])])
    base=np.array([.0957,.00833,1.4258,-17.878,.6664,1.5261,-1.6629])
    delta=np.max(abs(s[:,0,:7]-base),axis=1)
    n=int(np.sum(delta<1.e-4))
    rows.append(['all','reference_at_prior',len(a),n,*wil(n,len(a))])
    def pick(rep,idx,k):
        best=np.take_along_axis(idx,np.argsort(-rep[idx],axis=1,kind='stable')[:,:k+1],axis=1)
        return np.where(rep[best[:,:k]]>rep[best[:,k,None]],best[:,:k],-1)
    pred=pd.read_parquet(D/'host_scores/predictions.parquet')
    rng=np.random.default_rng(SEED)
    groups=[]
    for yr in (2021,2022,2023):
        ids=np.flatnonzero(a.year.to_numpy()==yr)
        groups.append(np.vstack([ids,rng.choice(ids,(B,len(ids)),replace=True)]))
    seed_rows=[]
    for arm in ['H1','H2']:
        for seed in range(82037,82042):
            v=np.full(len(a),-1.e6)
            v[924:]=np.where(archive.admit,pred[arm+'_'+str(seed)].fillna(-1.e6),-1.e6)
            for k in K:
                ids=np.concatenate([pick(v,group,k) for group in groups],axis=1)
                tp=((ids>=0)&ibc.to_numpy()[ids]).sum(1)
                denominator=ibc.to_numpy()[np.concatenate(groups,axis=1)].sum(1)
                en=tp/(ids>=0).sum(1)*2764/denominator
                seed_rows.append([arm,k,seed,tp[0],*np.quantile(tp[1:],[.025,.975]),en[0],*np.quantile(en[1:],[.025,.975])])
    out=D/'numerical';out.mkdir()
    write(out/'availability.csv',pd.DataFrame(rows,columns='scope quantity n count fraction low high'.split()))
    write(out/'chi2.csv',pd.DataFrame(median,columns='scope n median low high'.split()))
    write(out/'seed_intervals.csv',pd.DataFrame(seed_rows,columns='arm k seed tp tp_lo tp_hi enrichment en_lo en_hi'.split()))
    complete(out,valid=int(valid.sum()),unique_locations=len(np.unique(s[valid,0,:],axis=0)),reference_at_prior=n,posterior_sd_across_parents=np.std(s[valid,0,:],axis=0).tolist())
    print(len(a),sum(valid),n)
if __name__=='__main__':main()
