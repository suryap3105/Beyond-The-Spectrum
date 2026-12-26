"""Independent count and interval checks on sealed files only. No model loading."""
from common import *
from sklearn.metrics import roc_auc_score,brier_score_loss
from scipy.stats import binom
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)
def get(name):
    return pd.read_csv(D/'results'/(name+'.csv'),float_precision='round_trip')
def cuts():
    z=pd.read_csv(D/'calibration'/'thresholds.csv',float_precision='round_trip').set_index('arm')
    x=pd.read_csv(D/'calibration'/'single_omissions.csv',float_precision='round_trip')
    assert len(x)==50
    for n in [473,474]:
        assert binom.sf(n-1,n,.9925)<=.05<binom.sf(n-2,n,.9925)
    for a,t in z.iterrows():
        v=x[x.arm.eq(a)]
        assert v.omission_order.tolist()==[1,2,3,4,5]
        assert (v.change.iloc[1:]==0).all()
        assert v.omitted_score.iloc[0]==t.threshold
        close(v.omission_threshold.iloc[0],v.omitted_score.iloc[1])
        assert (v.n==473).all() and (v.k==473).all()
    return z
def verify_bootstrap(q,c):
    # Independent literal expansion of sampled parents rather than cumulative tie counts.
    rng=np.random.default_rng(1472026)
    arms=['P0prime','P1','P2']
    caps=c['capacity']
    y=q.y.to_numpy()
    b=2000
    n=len(y)
    weights=np.zeros((b+1,n),np.int16)
    weights[0]=1
    tp=np.zeros((3,3,b),int)
    rev=np.zeros_like(tp)
    for year in [2021,2022,2023]:
        ix=np.flatnonzero(q.year.to_numpy()==year)
        sampled=rng.choice(ix,size=(b,len(ix)),replace=True)
        rank=[]
        for a in arms:
            v=q[a].to_numpy()
            ok=ix[v[ix]>c['score_floor']]
            rank.append((ok[np.argsort(-v[ok],kind='stable')],v))
        for rep,draw in enumerate(sampled):
            w=np.bincount(draw,minlength=n)
            weights[rep+1,ix]=w[ix]
            for j,(order,scores) in enumerate(rank):
                expanded=np.repeat(order,w[order])
                top=expanded[:51]
                hits=y[top].cumsum()
                for i,k in enumerate(caps):
                    end=min(len(top),k)
                    while end>0 and end<len(top) and scores[top[end]]==scores[top[end-1]]:end-=1
                    rev[j,i,rep]+=end
                    tp[j,i,rep]+=hits[end-1] if end else 0
    assert hashlib.sha256(weights.tobytes()).hexdigest()==load(D/'results'/'receipt.json')['bootstrap_hash']
    ib=weights[1:,y].sum(axis=1)
    diff=get('paired_differences')
    for i,k in enumerate(caps):
        for j in [1,2]:
            row=diff[(diff.arm==arms[j])&(diff.K==k)&(diff.season=='pooled')].iloc[0]
            for key,mat in [('per_season',tp/3),('enrichment',tp/rev*n/ib),('recall',tp/ib)]:
                delta=mat[j,i]-mat[0,i]
                close(np.percentile(delta,[2.5,97.5]),[row[key+'_lo'],row[key+'_hi']])
                assert row[key+'_nboot']==b
    return b
def main():
    c,p=require('results')
    for stage in ['plan','fit','cal_scores','calibration','outer_scores']:
        rec=validate(stage)
        for f,h in rec['code'].items():
            assert hashlib.sha256(git('show',rec['implementation']+':E/'+f)).hexdigest()==h
    for f,h in load(D/'power'/'choice.json')['outputs'].items():pinned(D/'power'/f,h)
    assert sha(D/'power'/'choice.json')==c['pins']['E/power/choice.json']
    power=pd.read_csv(D/'power'/'plus_two.csv')
    use=power[(power.overlap==.5)&(power.reference_odds_multiplier==2)].sort_values('K')
    assert use.K.tolist()==[10,25,50] and (use.power<.80).all() and (use.successes/use.trials==use.power).all()
    assert c['analysis']=='estimation' and c['primary_K'] is None
    models=pd.read_csv(D/'fit'/'models.csv')
    roles=pd.read_csv(D/'plan'/'roles.csv')
    assert not roles.manifest_row.isin([340,908]).any() and roles.manifest_row.is_unique and roles.year.max()==2023
    allowed=set(roles.loc[roles.stage=='development','manifest_row'])
    for arm,group_models in models.groupby('arm'):
        tr=pd.read_csv(D/'fit'/(arm+'_training.csv'))
        assert set(tr.manifest_row)<=allowed and group_models.training_sha.nunique()==1 and (group_models.n==len(tr)).all()
    assert len(allowed)==924
    q=pd.read_parquet(D/'outer_scores'/'locked.parquet')
    lab=pd.read_parquet(D/'results'/'evaluation_labels.parquet')
    assert q.index.equals(lab.index) and q.manifest_row.equals(lab.manifest_row)
    q=q.join(lab[['y','kind','protected','automatic']])
    assert q.index.is_unique and len(q)==2764 and q.y.sum()==107
    thresholds=cuts()
    queues=get('queues')
    for row in queues.itertuples():
        a=row.arm
        selected=[]
        for yr in ([2021,2022,2023] if row.season=='pooled' else [int(row.season)]):
            ranks=q.loc[(q.year==yr)&(q[a]>-1e6),a].value_counts().sort_index(ascending=False)
            keys=ranks.index[ranks.cumsum()<=row.K]
            mask=(q.year==yr)&q[a].isin(keys)
            assert mask.equals(q.year.eq(yr)&q[a+'_K'+str(row.K)])
            selected.extend(q.index[mask])
        assert len(selected)==row.reviews and q.loc[selected,'y'].sum()==row.tp and row.tp+row.fp==row.reviews
        close(row.enrichment,row.tp/row.reviews*row.n/row.Ibc)
        close(row.recall,row.tp/row.Ibc)
        close(row.per_season,row.tp/(3 if row.season=='pooled' else 1))
    for r in get('paired_differences').itertuples():
        v=queues[(queues.K==r.K)&(queues.season==r.season)].set_index('arm')
        for m in ['per_season','enrichment','recall']:
            close(getattr(r,m),v.at[r.arm,m]-v.at['P0prime',m])
    tails=get('tail').set_index('arm')
    pos=get('per_positive')
    for r in get('NP_results').itertuples():
        a=r.arm
        call=q[a]>thresholds.loc[a,'threshold']
        assert (call==q[a+'_np']).all() and (call&q.y).sum()==r.tp and (call&~q.y).sum()==r.fp
        assert r.fp==r.IIb_fp+r.other_II_fp+r.peculiar_Ia_fp+r.other_Ia_fp
        close(roc_auc_score(q.y,q[a],max_fpr=.01),tails.at[a,'pauc'])
        ctrl=q.loc[~q.y,a].to_numpy()
        subset=pos[pos.arm.eq(a)].set_index('parent')
        assert len(subset)==107
        for idx,z in subset.iterrows():
            assert int((ctrl>=q.at[idx,a]).sum())==z.controls_at_or_above
        assert ((subset.controls_at_or_above<=20)&subset.protected).sum()==tails.at[a,'protected_le20']
    for r in get('brier').itertuples():
        sel=q['prob_'+r.arm].notna()
        if r.subset!='all':sel&=q['sparse'].eq(r.subset=='sparse')
        close(brier_score_loss(q.y[sel],q.loc[sel,'prob_'+r.arm]),r.brier)
    b=verify_bootstrap(q,c)
    dest=begin('verification')
    seal(dest,queue_rows=len(queues),paired_intervals=18,bootstrap_draws=b,verified_Ci=len(pos),
         models_refitted=0,model_calls=0,locked_inputs_verified=True,
         checks=['eligibility','registered power choice','training support','all pooled and annual queues',
          'all paired point estimates','literal rerank of primary bootstrap intervals','NP and omissions','ROC areas','per-positive ranks','Brier'])
    print('Verified',len(queues),'queue summaries, 18 paired interval pairs,',len(pos),'per-positive counts and 50 omissions.')
if __name__=='__main__':main()
