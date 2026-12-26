"""Historical and retrospective scorecards. Never handles prospective identities."""
import runpy,itertools
from pathlib import Path
globals().update({k:v for k,v in runpy.run_path(str(Path(__file__).with_name('study.py'))).items() if not k.startswith('_')})
from assess import metric
from score102 import ranks
from score import groups as archive_groups
from prospective import GATES,evaluate
from scipy.stats import binomtest
def load_meta():
    def load_table(k):return pd.read_csv(R/(k+'.csv'),index_col=0,float_precision='round_trip',dtype={'galaxy':str,'second_galaxy':str})
    h=T.read().query('clean')
    x=target()
    a=load_table('acquisition')
    z=load_table('hosts')
    assert x.index.equals(a.index) and x.index.equals(z.index) and h.index.equals(x.index[:len(h)])
    return h,x,a,z
def historical(h):
    out={};seen=[];cal=[]
    for k in range(5):
        with np.load(O/f'outer_{k}.npz') as a:
            assert a['stamp'].item()==B.sha(R/'plan.json')
            for key,ix in zip(['train','cal','cut','ids'],T.roles(h,k)):assert np.array_equal(ix,a[key])
            seen.extend(ix)
            for tag in a['policies']:
                out.setdefault(str(tag),np.full((len(h),4),np.nan))[ix]=a[tag]
            for tag,par in zip(a['names'],a['params']):
                cal.append(dict(key=tag,fold=k,Tcc=1/par[0],Tibc=1/par[1],threshold=par[2],infeasible=par[2]>1))
    assert sorted(seen)==list(range(len(h)))
    pd.DataFrame(cal).to_csv(R/'calibration.csv',index=False)
    return out
def archived():
    C.verify(R/'plan.json')
    C.verify(R/'forecast_seal.json')
    full,_,unseen,te=B.dataset()
    with np.load(M/'unlabelled.npz') as a:
        assert np.array_equal(full.index[te],a['ids'])
        out={k:a[k] for k in a.files if k!='ids'}
    full,y=B.join_labels(full,unseen,te)
    gr=archive_groups(full,y,te)
    f=full.iloc[te]
    p,d=B.get_controls(full,te)['F0']
    out['F0']=np.column_stack([p,d])
    for key in ['gr',FULL,'routed','merged','merged_host','fallback_host']:
        out['F0_then_'+key]=np.where((d>=0)[:,None],out['F0'],out[key])
    gr['sparse']=gr['enrolled']&~f.Q_D.values
    gr['well']=gr['enrolled']&f.Q_D.values
    gr['sparse_usable']=gr['sparse']&gr['usable']
    gr['unsupported']=gr['enrolled']&~gr['usable']
    return f,y[te],out,{k:gr[k] for k in ['enrolled','usable','matched','extra','sparse','well','sparse_usable','unsupported','usable_2025','usable_2026']}
def summarize(h,y,out,groups,cohort,a,z):
    a=a.loc[h.index];z=z.loc[h.index]
    rows=[];gates=[];coverage=[];sub=[];joint=[]
    allrows=groups['combined' if cohort=='dev' else 'enrolled']
    groups.update(host=allrows&z.distance_available.values,nohost=allrows&~z.distance_available.values,
                  spectral=allrows&z.source.isin(['SDSS_spec','2MRS']).values&z.distance_available.values,
                  photometric=allrows&z.source.eq('SDSS_photo').values&z.distance_available.values,
                  more_nights=allrows&(a.union_nights>a.nights).values)
    for name,m in groups.items():
        assert (y[m]>=0).all()
        for c in [-1,0,1,2]:
            jj=m&((y==c) if c>=0 else True)
            u=a[jj];v=z[jj]
            coverage.append(dict(cohort=cohort,group=name,truth=B.CL[c] if c>=0 else 'all',parents=sum(jj),
                gr=sum(u.ok),extra=sum(u.new_detection>0),det_visits=u.new_detection.sum(),
                forced=sum(u.forced>0),signed_visits=u.forced.sum(),negative=u.negative_forced.sum(),
                new_forced=sum(u.new_forced>0),new_signed=u.new_forced.sum(),
                limit=sum(u.limits>0),limits=u.limits.sum(),pre_limit=sum(u.pre_limits>0),
                novel_nights=(u.union_nights-u.nights).sum(),more_nights=sum(u.union_nights>u.nights),
                recovered=sum((out['merged'][jj,3]>=0)&~u.ok.values),union_only=sum(u.union_ok.values&(out['merged'][jj,3]<0)),
                no_candidate=sum(v.galaxy.isna()),ambiguous=sum(~v.accepted&v.galaxy.notna()),assigned=sum(v.accepted),
                qualified_distance=sum(v.distance_available),SDSS_spec=sum(v.distance_available&v.source.eq('SDSS_spec')),
                infrared=sum(v.distance_available&v.source.eq('2MRS')),photo=sum(v.distance_available&v.source.eq('SDSS_photo')),
                spec_and_photo=sum(v.accepted&v.spec_z.notna()&v.photo_z.notna()),rival=sum(v.distance_available&v.second_z.notna())))
        for key,val in out.items():
            stats=metric(y[m],val[m])
            row=dict(cohort=cohort,key=key,group=name,**stats)
            rows.append(row)
            if 'AP' in stats:
                passed=evaluate(stats)
                for field,(threshold,sign) in GATES.items():
                    gates.append(dict(cohort=cohort,key=key,group=name,metric=field,threshold=threshold,actual=stats[field],
                        margin=sign*(stats[field]-threshold),passed=passed[field]))
            if name in ('original','combined','enrolled','sparse','extra') and key in ('gr',FULL,'routed','merged','host','fallback_host','F0'):
                for st in sorted(set(h.subtype.values[m].astype(str))):
                    j=m&(h.subtype.values.astype(str)==st)
                    sub.append(dict(cohort=cohort,group=name,key=key,subtype=st,n=sum(j),Ibc=sum((y==2)&j),
                        as_Ia=sum(val[j,3]==0),as_II=sum(val[j,3]==1),as_Ibc=sum(val[j,3]==2),abstentions=sum(val[j,3]<0)))
            if key!='gr':
                u=m&(out['gr'][:,3]>=0)&(val[:,3]>=0)
                if not u.any() or len(np.unique(y[u]))<3:continue
                v=metric(y[u],val[u]);w=metric(y[u],out['gr'][u])
                joint.append(dict(group=name,key=key,n=sum(u),Ibc=sum(y[u]==2),decision_changes=sum(out['gr'][u,3]!=val[u,3]),
                    **{k:v[k]-w[k] for k in ['TP','FP','AP','recall','low','loss','balanced','FPR','ECE']}))
    for key,val in [('metrics',rows),('coverage',coverage),('gates',gates),('subtypes',sub),('paired_support',joint)]:
        pd.DataFrame(val).to_csv(R/(cohort+'_'+key+'.csv'),index=False)
    return pd.DataFrame(rows)
def draws(y,preds,grp,cohort,keys,all_effects):
    # Use the same supported scores to compare ranks. Retain every Ibc for the policy's recall.
    m=grp&(preds['gr'][:,3]>=0)
    y0=y[grp];t=y[m]
    cnt=np.ones((1001,len(t)),np.int16)
    full=np.ones((1001,len(y0)),np.int16)
    rng=np.random.default_rng(102204)
    for k in range(1,len(cnt)):
        cnt[k]=np.bincount(B.resample(rng,t,np.arange(len(t))),minlength=len(t))
        full[k]=np.bincount(B.resample(rng,y0,np.arange(len(y0))),minlength=len(y0))
    fields=['AP','low','recall','FPR','loss','balanced','ECE']
    def vector(v):
        assert np.all(v[m,3]>=0)
        scores=v[m,:3];d=v[grp,3]
        r=ranks(t,scores[:,2],cnt)
        tp=full[:,y0==2]@(d[y0==2]==2).astype(int)
        fp=full[:,y0!=2]@(d[y0!=2]==2).astype(int)
        loss=-np.log(scores[np.arange(len(t)),t].clip(1e-12))
        bal=loss/(3*np.bincount(t)[t])
        ece=np.zeros(len(cnt))
        bins=(scores[:,2]*10).astype(int).clip(0,9)
        err=scores[:,2]-(t==2)
        for b in np.unique(bins):
            ix=bins==b
            ece+=np.abs(cnt[:,ix]@err[ix])/len(t)
        return np.column_stack([r,tp/sum(y0==2),fp/sum(y0!=2),cnt@loss/len(t),cnt@bal,ece])
    v={k:vector(preds[k]) for k in keys}
    rows=[]
    for name in keys[1:]:
        delta=v[name]-v['gr']
        for j,c in enumerate(fields):
            l,u=np.quantile(delta[1:,j],[.005,.995] if j==0 else [.025,.975])
            rows.append(dict(group=cohort,reference='gr',key=name,metric=c,delta=delta[0,j],lower=l,upper=u,level=.99 if j==0 else .95))
    if all_effects:
        bits=2*((np.arange(16)[:,None]>>np.arange(4))&1)-1
        allv=np.stack([v[label(i)] for i in range(16)])
        tests=[];names=[]
        for size in range(1,5):
            for comb in itertools.combinations(range(4),size):
                d=(np.prod(bits[:,comb],1)*2**size/16)@allv.reshape(16,-1)
                tests.append(d.reshape(len(cnt),-1))
                names.append(' x '.join(BITS[i] for i in comb))
        ap=np.stack(tests[:10])[:,:,0]
        sigma=ap[:,1:].std(axis=1,ddof=1)
        q=np.quantile(np.max(np.abs((ap[:,1:]-ap[:,:1])/np.maximum(sigma[:,None],1.e-12)),axis=0),.95)
        result=[]
        for i,(name,test) in enumerate(zip(names,tests)):
            for j,field in enumerate(fields):
                l,u=np.quantile(test[1:,j],[.025,.975])
                width=q*sigma[i] if i<10 and j==0 else np.nan
                result.append(dict(factors=name,metric=field,delta=test[0,j],lower=l,upper=u,sim_lower=test[0,j]-width,sim_upper=test[0,j]+width))
        pd.DataFrame(result).to_csv(R/'effects.csv',index=False)
    return rows
def refits(h,y):
    rows=[]
    for i in range(25):
        with np.load(O/f'refit_{i:02}.npz') as a:
            assert a['stamp'].item()==B.sha(R/'plan.json')
            for key,ids in zip(['train','cal','cut','ids'],T.roles(h,i%5,i)):assert np.array_equal(a[key],ids)
            u=h.original.values[ids];t=y[ids][u]
            ref=metric(t,a['gr'][u])
            for key in ['host',FULL]:
                v=metric(t,a[key][u])
                rows.append(dict(rep=i,key=key,**{k:v[k]-ref[k] for k in ['AP','low','recall','FPR','loss','balanced','ECE']}))
    pd.DataFrame(rows).to_csv(R/'refits.csv',index=False)
def proximity(h,arc,z):
    # Only for diagnostic comparison after forecast seal. Reference redshifts can share the same underlying spectrum.
    ref=pd.concat([h.snapshot_z,arc.redshift]).reindex(z.index)
    out=[]
    for key in ['photo','spec','priority']:
        est=z.z if key=='priority' else z[key+'_z']
        err=z.ze if key=='priority' else z[key+'_e']
        for cohort in ['development','retrospective']:
            for level,m in [('accepted',z.accepted),('strict',z.assoc_weight.ge(.95)&z.accepted),('rejected',~z.accepted)]:
                j=ref.gt(0)&est.gt(0)&z.cohort.eq(cohort)&m
                if not sum(j):continue
                d=est[j]-ref[j]
                out.append(dict(cohort=cohort,key=key,association=level,n=sum(j),bias=d.median(),median_abs_dz=d.abs().median(),
                    within_error=np.mean(abs(d)<=err[j]),beyond_3sigma=np.mean(abs(d)>3*err[j]),
                    dz_gt_01=sum(abs(d)>.01),dz_gt_03=sum(abs(d)>.03)))
    pd.DataFrame(out).to_csv(R/'agreement.csv',index=False)
def main():
    C.verify(R/'plan.json');C.verify(R/'forecast_seal.json')
    h,x,a,z=load_meta()
    y=h.truth.map(B.codes).to_numpy(int)
    o=h.original.values;q=h.Q_D.values
    groups=dict(original=o,combined=h.clean.values,dated=h.dated.values,added=~o,sparse=~q,original_sparse=o&~q,well=q,
        sparse_added=~o&~q,matched=o&h.prior_support.values,early=o&h.era.lt(2021).values,late=o&h.era.ge(2021).values)
    for src in h.source.unique():groups['source_'+src]=h.source.eq(src).values
    pred=historical(h)
    dev=summarize(h,y,pred,groups,'dev',a,z)
    print('Historical evaluation complete',flush=True)
    refits(h,y)
    f,t,out,gs=archived()
    archive=summarize(f,t,out,gs,'archive',a,z)
    proximity(h,f,z)
    print('Sealed archive evaluated',flush=True)
    keys=[label(i) for i in range(16)]+['spec','photo','fallback_host','routed','presence','source_counts','zonly','absolute']
    paired=draws(y,pred,o,'original',keys,True)
    shortlist=['gr','host',label(14),FULL,'routed','fallback_host']
    for u in ['sparse','combined']:paired+=draws(y,pred,groups[u],u,shortlist,False)
    for u in ['enrolled','sparse']:paired+=draws(t,out,gs[u],'archive_'+u,shortlist,False)
    pd.DataFrame(paired).to_csv(R/'paired.csv',index=False)
    print('Paired draws complete',flush=True)
    decision(dev,archive,pd.DataFrame(paired))
def decision(dev,archive,paired):
    ref=dev[dev.group.eq('original')&~dev.key.str.startswith('test_')]
    v=paired[paired.group.eq('original')&paired.key.eq(FULL)].set_index('metric')
    better=all(v.loc[k,'delta']>=.01 and v.loc[k,'lower']>0 for k in ['AP','recall'])
    noninf=all(v.loc[k,'lower']>=-.01 for k in ('AP','low')) and all(v.loc[k,'upper']<=lim for k,lim in [('ECE',.01),('loss',.025),('balanced',.025)])
    info=dict(historical_policies=len(ref),all_eight=int((ref.gates==8).sum()),all_eight_full_support=int(ref.passes.sum()),
        primary_gains=bool(better),primary_noninferiority=bool(noninf),archive_pass=int(archive.query("group=='enrolled'").passes.sum()),
        verified_feature_receipts=False,independently_registered=False,independent_Ibc=0,minimum=100,
        V97_paired_loss_upper=None,open_V11=False,earliest_original_window='2028-03-03')
    (R/'readiness.json').write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':main()
