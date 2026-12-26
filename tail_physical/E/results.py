"""Outer analysis only, isolated from training and prediction modules."""
from common import *
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from itertools import combinations
YEARS=[2021,2022,2023]
BLIND=['P0prime','P1','P2']
def outcomes(z):
    fn='ibc_comparison/direct/events.csv'
    path=pinned(ROOT/fn,load(D/'plan'/'inputs.json')[fn])
    pairs={str(k).encode()+b','+str(v).encode() for k,v in z.oid.items()}
    with path.open('rb') as fh:
        data=io.BytesIO(fh.readline()+b''.join(row for row in fh if b','.join(row.split(b',',2)[:2]) in pairs))
    cols=['parent','oid','label','family','period','arm','automatic','protected']
    t=pd.read_csv(data,usecols=cols).query('arm=="assisted"').set_index('parent')
    assert len(t)==2764 and t.index.is_unique and set(t.index)==set(z.index)
    t=t.loc[z.index]
    assert t.oid.eq(z.oid).all() and t.period.eq('2021-23').all()
    t['kind']=t.label.map(group)
    t['y']=t.kind.eq(1)
    assert t.y.eq(t.family.eq('Ibc')).all() and t.y.sum()==107 and t.kind.eq(2).sum()==34 and t.kind.eq(3).sum()==26
    for k,tp,fp in [('automatic',71,20),('protected',74,39)]:
        assert (int((t[k]&t.y).sum()),int((t[k]&~t.y).sum()))==(tp,fp)
    return t[['label','kind','y','automatic','protected']]
def fraction(x,y):
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.where(np.asarray(y)>0,np.divide(x,y),np.nan)
def interval(n,x):
    sample=x[1:]
    b=sample[np.isfinite(sample)]
    l,h=np.quantile(b,[.025,.975]) if len(b) else (np.nan,np.nan)
    return {n:float(x[0]),n+'_lo':l,n+'_hi':h,n+'_nboot':len(b)}
def multiplicity(n,B,rng):
    ix=rng.integers(n,size=(B,n))+n*np.arange(B)[:,None]
    counts=np.bincount(ix.ravel(),minlength=B*n).reshape(B,n).astype('i2')
    assert (counts.sum(axis=1)==n).all()
    return np.vstack([np.ones(n,dtype='i2'),counts])
def sample(q,c):
    w=np.zeros((c['bootstrap']['draws']+1,len(q)),dtype='i2')
    rng=np.random.default_rng(c['bootstrap']['seed'])
    for yr in YEARS:
        ix=np.flatnonzero(q.year.to_numpy()==yr)
        w[:,ix]=multiplicity(len(ix),len(w)-1,rng)
    assert (w.sum(axis=1)==len(q)).all()
    return w
def desc(q,sl,arm,call):
    sel=call&sl
    y=q.y.to_numpy()
    I=int(y[sl].sum())
    n=int(sl.sum())
    tp=int((sel&y).sum())
    fp=int(sel.sum())-tp
    prot=q.protected.to_numpy()&y
    ns=int((sel&q['sparse'].to_numpy()).sum())
    out=dict(n=n,Ibc=I,controls=n-I,reviews=tp+fp,tp=tp,fp=fp,protected_n=int((prot&sl).sum()),
             protected_tp=int((prot&sel).sum()),sparse_reviews=ns,sparse_tp=int((sel&y&q['sparse'].to_numpy()).sum()),
             **rates('recall',tp,I),**rates('precision',tp,tp+fp),**rates('fpr',fp,n-I))
    for k,name in [(0,'other_Ia'),(2,'IIb'),(3,'peculiar_Ia'),(4,'other_II')]:
        hits=q.kind.to_numpy()==k
        subn=int((hits&sl).sum())
        err=int((hits&sel).sum())
        out.update({name+'_n':subn,name+'_fp':err},**rates(name+'_fpr',err,subn))
    return out
def coverage(q,sl,arm):
    status=q.known_status if arm.startswith('A_') else q.free_status
    admits=q[arm+'_admit'] if arm in ('combined','combined_blind') else q.admit
    rankable=q[arm]>-1e6
    data={}
    for label,mask in [('admitted',admits),('rankable',rankable),('supported',status.eq('fit')),
                       ('failed',status.eq('failed')),('insufficient',status.eq('insufficient')),
                       ('sparse',q['sparse']),('missing_catalog_z',~q.has_z)]:
        count=int((sl&mask.to_numpy()).sum())
        data[label]=count
        data[label+'_Ibc']=int((mask&q.y&sl).sum())
        data.update(rates(label+'_fraction',count,int(sl.sum())))
    return data
def season_boot(q,w,arm,sl,ks):
    j=np.flatnonzero(sl & q[arm].gt(-1e6).to_numpy())
    ix=j[np.argsort(-q[arm].to_numpy()[j],kind='stable')]
    sc=q[arm].to_numpy()[ix]
    assert len(sc)>max(ks)
    # At each exact tied margin, every copy stays together. No lower block can be skipped in.
    ends=np.r_[np.flatnonzero(sc[:-1]!=sc[1:]),len(sc)-1]
    z=w[:,ix]
    cum=np.cumsum(z,axis=1,dtype='i4')[:,ends]
    ctp=np.cumsum(z*q.y.to_numpy()[ix],axis=1,dtype='i4')[:,ends]
    j=np.arange(len(w))
    result={}
    for k in ks:
        last=(cum<=k).sum(axis=1)-1
        r=np.where(last>=0,cum[j,last],0)
        t=np.where(last>=0,ctp[j,last],0)
        frozen=sl&q[arm+'_K'+str(k)].to_numpy()
        assert r[0]==frozen.sum() and t[0]==q.y.to_numpy()[frozen].sum()
        assert (r<=k).all() and (t<=r).all()
        result[k]=(t,r)
    return result
def queue_analysis(q,w,arms,ks,dest):
    rows=[];paired=[];overlap=[]
    y=q.y.to_numpy()
    summaries={}
    for yr in YEARS+['pooled']:
        sl=np.ones(len(q),bool) if yr=='pooled' else q.year.eq(yr).to_numpy()
        seasons=3 if yr=='pooled' else 1
        ib=w[:,sl&y].sum(axis=1)
        n=int(sl.sum())
        for arm in arms:
            if seasons==1:
                samples=season_boot(q,w,arm,sl,ks)
            for k in ks:
                if seasons==1:t,r=samples[k]
                else:
                    t,r=[sum(summaries[(a,arm,k)][name] for a in YEARS) for name in ['total_tp','total_reviews']]
                metrics=dict(total_tp=t,total_reviews=r,per_season=t/seasons,
                    yield100=100*fraction(t,r),enrichment=fraction(t*n,r*ib),recall=fraction(t,ib),
                    slot_yield100=100*t/(k*seasons))
                summaries[(yr,arm,k)]=metrics
                m=q[arm+'_K'+str(k)].to_numpy()
                row=dict(season=yr,arm=arm,K=k,unused_slots=k*seasons-int(r[0]),**desc(q,sl,arm,m))
                for name,x in metrics.items():
                    if name!='recall':row.update(interval(name,x))
                rows.append(row)
                ref=q['P0prime_K'+str(k)].to_numpy()
                common=(m&ref&sl)
                union=(m|ref)&sl
                overlap.append(dict(season=yr,K=k,arm=arm,reference='P0prime',common=common.sum(),union=union.sum(),
                    jaccard=common.sum()/union.sum() if union.any() else np.nan,ibc_shared=(common&y).sum(),
                    ibc_added=(m&~ref&sl&y).sum(),ibc_removed=(~m&ref&sl&y).sum()))
        for k in ks:
            for arm in ['P1','P2']:
                r=dict(season=yr,K=k,arm=arm,reference='P0prime',n=n,Ibc=int(ib[0]),seasons=seasons)
                for name in ['per_season','enrichment','recall','yield100']:
                    r.update(interval(name,summaries[(yr,arm,k)][name]-summaries[(yr,'P0prime',k)][name]))
                paired.append(r)
    table(dest/'queues.csv',rows)
    table(dest/'paired_differences.csv',paired)
    table(dest/'overlap.csv',overlap)
def pauc(scores,y,w,cap=.01):
    # Integrate each weighted empirical ROC with grouped score ties, clipping the last segment.
    idx=np.argsort(-scores,kind='stable')
    s=scores[idx]
    t=y[idx]
    starts=np.r_[0,np.flatnonzero(s[:-1]!=s[1:])+1]
    result=[]
    for chunk in np.array_split(w,20):
        m=chunk[:,idx]
        dx=np.add.reduceat(m*(~t),starts,axis=1,dtype='i4')
        dy=np.add.reduceat(m*t,starts,axis=1,dtype='i4')
        dx=dx/dx.sum(axis=1)[:,None]
        dy=dy/dy.sum(axis=1)[:,None]
        left=dx.cumsum(axis=1)-dx
        height=dy.cumsum(axis=1)-dy
        portion=np.minimum(dx,np.maximum(0.,cap-left))
        area=np.sum(portion*(height+.5*dy*portion/np.where(dx>0,dx,1)),axis=1)
        result.extend(.5*(1+(area-.5*cap**2)/(cap-.5*cap**2)))
    result=np.array(result)
    for i in [0,1,300,1999]:
        assert abs(result[i]-roc_auc_score(y,scores,max_fpr=cap,sample_weight=w[i]))<1.e-10
    return result

def diagnostics(q,w,arms,dest,chosen):
    sl=np.ones(len(q),bool)
    y=q.y.to_numpy()
    prot=q.protected.to_numpy()&y
    n_pos=w[:,y].sum(axis=1)
    calls={}
    vals={}
    summary=[];positive=[];tail=[];diff=[]
    for arm in arms:
        m=q[arm+'_np'].to_numpy()
        calls[arm]=m
        raw=q[arm].to_numpy()
        assert np.isfinite(raw).all()
        z=np.sort(raw[~y])
        ci=len(z)-np.searchsorted(z,raw,side='left')
        adm=q[arm+'_admit'].to_numpy() if arm in ['combined','combined_blind'] else q.admit.to_numpy()
        eligible=raw>-1e6
        assert not (m&~eligible).any()
        why=np.select([~adm,~eligible,m],['not admitted','no physical score','automatic'],default='below or tied with threshold')
        row=dict(arm=arm,**desc(q,sl,arm,m),**coverage(q,sl,arm),
             not_admitted_Ibc=int((y&~adm).sum()),admitted_unrankable_Ibc=int((y&adm&~eligible).sum()),
             below_threshold_Ibc=int((y&eligible&~m).sum()),uncertain=int((adm&~m).sum()))
        summary.append(row)
        vals[arm]=pauc(raw,y,w)
        tail.append(dict(arm=arm,n=len(q),Ibc=int(y.sum()),controls=int((~y).sum()),
            **interval('pauc',vals[arm]),ci_le20=int((y&(ci<=20)).sum()),
            **rates('ci_le20_rate',int((y&(ci<=20)).sum()),int(y.sum())),protected=int(prot.sum()),
            protected_le20=int((prot&(ci<=20)).sum()),**rates('protected_le20_rate',int((prot&(ci<=20)).sum()),int(prot.sum()))))
        for i in np.flatnonzero(y):
            positive.append(dict(parent=q.index[i],year=int(q.year.iloc[i]),arm=arm,
                sparse=bool(q['sparse'].iloc[i]),label=q.label.iloc[i],protected=bool(prot[i]),admitted=bool(adm[i]),
                rankable=bool(eligible[i]),raw=q[arm+'_raw'].iloc[i],controls_at_or_above=int(ci[i]),NP=why[i],
                **{'K'+str(k):bool(q[arm+'_K'+str(k)].iloc[i]) for k in [10,25,50]}))
    for ref in ['P0prime','combined','combined_blind']:
        for arm in BLIND:
            if arm!=ref:
                diff.append(dict(arm=arm,reference=ref,**interval('pauc_difference',vals[arm]-vals[ref])))
    old=calls['combined'];cur=calls[chosen]
    plus=int((y&cur&~old).sum());minus=int((y&old&~cur).sum())
    delta=(w[:,y&cur].sum(axis=1)-w[:,y&old].sum(axis=1))/n_pos
    mcn=dict(arm=chosen,reference='combined',Ibc=int(y.sum()),gained=plus,lost=minus,both=int((y&old&cur).sum()),
        neither=int((y&~old&~cur).sum()),exact_two_sided_p=binomtest(plus,plus+minus,.5).pvalue if plus+minus else 1.,
        **interval('paired_recall_difference',delta))
    table(dest/'NP_results.csv',summary)
    table(dest/'per_positive.csv',positive)
    table(dest/'tail.csv',tail)
    table(dest/'paired_pauc.csv',diff)
    table(dest/'mcnemar.csv',[mcn])
def strata(q,arms,ks,dest):
    rows=[];fp=[]
    slices=[('period',str(yr),q.year.eq(yr)) for yr in YEARS]
    slices.extend([('sparsity',str(v),q['sparse'].eq(v)) for v in [True,False]])
    slices.extend([('fit',v,q.free_status.eq(v)) for v in ['fit','insufficient','failed']])
    slices.extend([('pipeline',str(yr)+' '+src,q.year.eq(yr)&q.pipeline.eq(src))
           for yr in YEARS for src in sorted(q.pipeline.unique())])
    for arm in arms:
        for kind,value,mask in slices:
            sl=mask.to_numpy()
            cov=coverage(q,sl,arm)
            for policy in ['np']+['K'+str(k) for k in ks]:
                call=q[arm+'_'+policy].to_numpy()
                r=desc(q,sl,arm,call)
                rows.append(dict(arm=arm,stratum=kind,value=value,policy=policy,**cov,**r,
                    enrichment=r['precision']*r['n']/r['Ibc'] if r['Ibc'] else np.nan))
        for policy in ['np']+['K'+str(k) for k in ks]:
            sel=q.loc[q[arm+'_'+policy]&~q.y]
            for label,j in sel.groupby('label'):
                n=int(q.label.eq(label).sum())
                fp.append(dict(arm=arm,policy=policy,label=label,n=n,FP=len(j),**rates('selected_rate',len(j),n)))
    table(dest/'strata.csv',rows)
    table(dest/'false_positive_subtypes.csv',fp)
def rel(q,w,dest):
    y=q.y.to_numpy()
    rows=[];reliability=[]
    for arm in BLIND:
        prob=q['prob_'+arm].to_numpy()
        for grp,sel in [('all',np.ones(len(q),bool)),('sparse',q['sparse'].to_numpy()),('non_sparse',~q['sparse'].to_numpy())]:
            good=sel&np.isfinite(prob)
            assert np.array_equal(good,sel&q.free_status.eq('fit').to_numpy())
            weights=w[:,good].astype(float)
            observed=y[good].astype(float)
            f=prob[good]
            assert np.all((f>=0)&(f<=1))
            bs=fraction(weights@((observed-f)**2),weights.sum(axis=1))
            rows.append(dict(arm=arm,subset=grp,n=int(sel.sum()),supported=int(good.sum()),unscored=int(sel.sum()-good.sum()),
                 ibc=int(observed.sum()),**interval('brier',bs),**rates('coverage',int(good.sum()),int(sel.sum()))))
            bins=np.minimum((10*f).astype(int),9)
            for i in range(10):
                m=bins==i
                count=int(m.sum())
                npos=int(observed[m].sum())
                ww=weights[:,m]
                avg=fraction(ww@f[m],ww.sum(axis=1))
                reliability.append(dict(arm=arm,subset=grp,lower=i/10,upper=(i+1)/10,n=count,ibc=npos,
                      **interval('mean_prediction',avg),**rates('observed_rate',npos,count)))
    table(dest/'brier.csv',rows)
    table(dest/'reliability.csv',reliability)
def stability(q,log,chosen,c,dest):
    arms=[chosen]+log['seed_names']
    seeds=[c['seed']]+c['secondary_seeds']
    stats=[];pairs=[];spread=[]
    for period in YEARS+['pooled']:
        sl=q.year.eq(period).to_numpy() if period!='pooled' else np.ones(len(q),bool)
        for k in c['capacity']:
            picks=[]
            for arm,seed in zip(arms,seeds):
                call=q[arm+'_K'+str(k)].to_numpy()
                picks.append(call&sl)
                stats.append(dict(period=period,K=k,arm=arm,seed=seed,**desc(q,sl,arm,call)))
            ids=[]
            for i,j in combinations(range(5),2):
                inter=int((picks[i]&picks[j]).sum())
                union=int((picks[i]|picks[j]).sum())
                jac=inter/union if union else np.nan
                pairs.append(dict(period=period,K=k,seed1=seeds[i],seed2=seeds[j],intersection=inter,union=union,jaccard=jac))
                ids.append(jac)
            tp=[int((q.y.to_numpy()&m).sum()) for m in picks]
            spread.append(dict(period=period,K=k,seeds=len(arms),TP_min=min(tp),TP_median=np.median(tp),TP_max=max(tp),
                     jaccard_min=min(ids),jaccard_median=np.median(ids),jaccard_max=max(ids)))
    table(dest/'seed_counts.csv',stats)
    table(dest/'seed_overlap.csv',pairs)
    table(dest/'seed_spread.csv',spread)
def main():
    c,p=require('outer_scores')
    assert c['analysis']=='estimation'
    for name in ['plan','cal_scores','calibration','fit']:validate(name)
    log=validate('outer_scores')
    assert git('show','2fc658d:E/outer_scores/receipt.json')==(D/'outer_scores/receipt.json').read_bytes()
    z=parents().query('stage=="evaluation"')
    q=pd.read_parquet(D/'outer_scores'/'locked.parquet')
    assert q.index.equals(z.index)
    dest=D/'results'
    assert [v.name for v in dest.iterdir()]==['evaluation_labels.parquet']
    saved=pinned(dest/'evaluation_labels.parquet','6e0c99c278e00972b55e1c2b0b71e46b71656abdfbe8b25bd80306539a131ab8')
    verify_tracked(saved)
    linked=pd.read_parquet(saved)
    assert linked.index.equals(z.index) and linked.manifest_row.equals(q.manifest_row)
    y=linked[['label','kind','y','automatic','protected']]
    q=q.join(y)
    assert q.y.sum()==107 and q.index.equals(z.index)
    w=sample(q,c)
    arms=log['arms']
    chosen=load(D/'fit'/'selection.json')['selected_for_diagnostics']
    queue_analysis(q,w,arms,c['capacity'],dest)
    diagnostics(q,w,arms,dest,chosen)
    strata(q,arms,c['capacity'],dest)
    rel(q,w,dest)
    stability(q,log,chosen,c,dest)
    report=[]
    for period,n in [('2024',1298),('2025',1239),('2026 H1',363)]:
        report.append(dict(period=period,original_parents=n,eligible=0,classification='report only',
                    result='unavailable, identity quarantine unchanged'))
    table(dest/'report_only.csv',report)
    seal(dest,outer_commit='2fc658d68a71f50e99f0a17d52482a9079add0bd',n=len(q),ibc=int(q.y.sum()),
          protected=int((q.protected&q.y).sum()),bootstrap_hash=hashlib.sha256(w.tobytes()).hexdigest(),
          intervals='Wilson for binomial rates, 2000 shared within-season parent percentile draws otherwise',
          retrospective=True,independent_confirmation=False)
    print('Completed',len(q),'held-out retrospective parents and',len(w)-1,'shared parent draws.')
if __name__=='__main__':main()
