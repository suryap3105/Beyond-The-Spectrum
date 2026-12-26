from host import *
from scipy.stats import rankdata
from a_results import stats,ratio,SEED,K,B
def percentile(x):
    good=np.isfinite(x)
    r=rankdata(np.where(good,x,np.inf),axis=1)
    r[~good]=np.nan
    return r
def queue(values,ids,k):
    # Include an entire tie only when it fits.
    rows=np.argsort(-values,axis=1,kind='stable')[:,:k+1]
    top=np.take_along_axis(values,rows,axis=1)
    idx=np.take_along_axis(ids,rows[:,:k],axis=1)
    cutoff=np.nan_to_num(top[:,k,None],nan=-np.inf)
    return np.where(top[:,:k]>cutoff,idx,-1)
def calc(s,ids):
    vals={n:v[ids] for n,v in s.items()}
    common=np.isfinite(vals['P0'])&np.isfinite(vals['SP'])
    n=common.sum(axis=1,keepdims=True)
    vals['H3']=(percentile(np.where(common,vals['P0'],np.nan))+percentile(np.where(common,vals['SP'],np.nan)))/(2*n)
    return {(name,k):queue(v,ids,k) for name,v in vals.items() for k in K}
def main():
    a,h=setup('host_results.py','a_results.py')
    checked('host_scores')
    for folder in ['a_results','a_cv','a_spp']:confirmed(folder)
    seedpred=pd.read_parquet(D/'host_scores/predictions.parquet')
    ref=pd.read_csv(D/'a_cv/frozen.csv',float_precision='round_trip')
    sp=pd.read_csv(D/'a_spp/chronological.csv',float_precision='round_trip')
    assert np.array_equal(ref.manifest_row,a.manifest_row[924:]) and np.array_equal(sp.idx,seedpred.idx)
    data=pd.read_parquet(D/'b_prelabel/audit.parquet')
    assert data.parent.equals(a.parent)
    val=a.iloc[924:].reset_index(drop=True)
    data=data.iloc[924:].reset_index(drop=True)
    admit=ref.admit.to_numpy()
    scores=dict(P0=ref.P0prime_raw.to_numpy(),SP=sp.SP.to_numpy(),H1=seedpred.H1_82037.to_numpy(),H2=seedpred.H2_82037.to_numpy())
    scores={n:np.where(admit,x,np.nan) for n,x in scores.items()}
    y=families(a).to_numpy()[924:]
    yes=y==1
    assert len(y)==2764 and yes.sum()==107 and admit.sum()==1799
    rng=np.random.default_rng(SEED)
    boot=[]
    results={}
    for yr in [2021,2022,2023]:
        ids=np.flatnonzero(val.year==yr)
        drawn=np.vstack([ids,rng.choice(ids,(B,len(ids)),replace=True)])
        boot.append(drawn)
        for key,sel in calc(scores,drawn).items():results.setdefault(key,[]).append(sel)
    results={key:np.concatenate(parts,axis=1) for key,parts in results.items()}
    sampled=np.concatenate(boot,axis=1)
    labels=['other_Ia','Ibc','IIb','peculiar_Ia','other_II']
    subsets={'all':np.ones(len(y),bool),'hosted':data.associated.to_numpy(),'unassociated':(~data.associated).to_numpy(),
       'apparent_hostless':data.status.eq('apparent_hostless').to_numpy(),'sparse':val['sparse'].to_numpy(),'non_sparse':(~val['sparse']).to_numpy()}
    for yr in [2021,2022,2023]:subsets[str(yr)]=val.year.eq(yr).to_numpy()
    rows=[];members=[];stability=[]
    for (arm,k),sel in results.items():
        ix=sel[0];ix=ix[ix>=0]
        assert np.unique(ix).size==len(ix) and all(admit[ix])
        if arm=='P0':assert set(ix)==set(np.flatnonzero(ref['P0prime_K'+str(k)]))
        for i in ix:members.append([arm,k,i+924,val.loc[i,'year'],labels[y[i]]])
    for scope,flag in subsets.items():
        n=flag[sampled].sum(axis=1)
        p=(flag&yes)[sampled].sum(axis=1)
        def add(key,arm,metric,x,take=None):
            kind='paired bootstrap' if '-' in arm else 'bootstrap'
            ci=stats(x[1:])
            if take is not None and metric in ['precision','recall']:
                kind='Wilson'
                ci=[*wil(take[0],take[1] if metric=='precision' else p[0])[1:],0]
            rows.append([scope,key,arm,n[0],p[0],metric,x[0],*ci,kind])
        for k in K:
            summary={}
            for arm in ['P0','SP','H1','H2','H3']:
                ix=results[arm,k]
                use=(ix>=0)&flag[ix]
                take=use.sum(axis=1)
                tp=(use&yes[ix]).sum(axis=1)
                prec=ratio(tp,take)
                q=dict(reviews=take,tp=tp,fp=take-tp,precision=prec,recall=ratio(tp,p),enrichment=ratio(prec,ratio(p,n)))
                for i,c in enumerate(labels):
                    if i!=1:q[c]=(use&(y[ix]==i)).sum(axis=1)
                summary[arm]=q
                for name,values in q.items():add(k,arm,name,values,(tp[0],take[0]))
            for base in ['P0','SP']:
                for arm in summary:
                    if arm==base:continue
                    for name,v in summary[arm].items():
                        add(k,arm+'-'+base,name,v-summary[base][name])
    from itertools import combinations
    for arm in ['H1','H2']:
        for k in K:
            sets={}
            for seed in range(82037,82042):
                v=seedpred[arm+'_'+str(seed)].to_numpy()
                idx=np.concatenate([queue(np.where(admit[x[:1]],v[x[:1]],np.nan),x[:1],k)[0] for x in boot])
                ids=idx[idx>=0]
                sets[seed]=set(ids)
                n=len(ids);p=int(yes[ids].sum())
                stability.append([arm,k,seed,n,p,n-p,*wil(p,n),*wil(p,107),p/n*2764/107])
            assert sets[82037]==set(results[arm,k][0]) - {-1}
            for s,t in combinations(sets,2):
                both=len(sets[s]&sets[t]);either=len(sets[s]|sets[t])
                overlap.append([arm,k,s,t,both,either,both/either])
    out=D/'host_results';out.mkdir()
    for f,rr,key in [('summary',rows,'scope k arm n ibc metric value low high valid_draws method'),('members',members,'arm k idx year family'),
         ('seeds',stability,'arm k seed n tp fp precision p_lo p_hi recall r_lo r_hi enrichment'),('overlap',overlap,'arm k seed1 seed2 intersection union jaccard')]:
        write(out/(f+'.csv'),pd.DataFrame(rr,columns=key.split()))
    finish_model=pd.DataFrame(scores)
    finish_model['H3']=np.nan
    for z in boot:
        ids=z[0]
        common=np.isfinite(scores['P0'][ids])&np.isfinite(scores['SP'][ids])
        sub=ids[common]
        finish_model.loc[sub,'H3']=(rankdata(scores['P0'][sub])+rankdata(scores['SP'][sub]))/(2*len(sub))
    finish_model.insert(0,'idx',val.idx)
    write(out/'scores.csv',finish_model)
    complete(out,n=len(y),ibc=int(yes.sum()),draws=B,capacities=list(K))
if __name__=='__main__':
    overlap=[]
    main()
