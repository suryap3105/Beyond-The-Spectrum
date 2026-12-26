"""Phase-two design. Phase one is the entire post-refit frame, prior to reviewing outcomes."""
from protocol import *
V=BASE/'verification'
def allocate(z,spec):
    out=[]
    rng=np.random.default_rng(spec['seed'])
    for key,g in z.sort_index().groupby('stratum',sort=True):
        part=g.copy()
        n=len(part)
        zone=part.zone.iloc[0]
        rate=spec[zone]
        if part['sparse'].iloc[0]:rate*=spec['sparse_multiplier']
        if part.fit_status.iloc[0]!='fit':rate*=spec['no_fit_multiplier']
        k=min(n,max(spec['minimum'],int(np.ceil(n*rate))))
        part['stratum_n']=n
        part['draw_n']=k
        part['pi']=k/n
        part['ipw']=n/k
        part['draw']=False
        part.loc[rng.choice(part.index,k,replace=False),'draw']=True
        out.append(part)
    t=pd.concat(out).sort_index()
    assert (t.pi>0).all() and t.index.is_unique
    assert np.isclose(t.loc[t.draw,'ipw'].sum(),len(t))
    return t
def sample():
    if (V/'draw.json').exists():raise RuntimeError('Sampling already finalized')
    cfg,params,p=locked()
    meta=pd.read_parquet(W/'parents.parquet')
    d=p.xs(90,level=1)
    a=meta.loc[d.index,['survey','role','start','oid','year']].copy()
    a['decision']=d.combined_call
    a['score']=d.combined_raw
    a['admission']=d.combined_admit
    a['n']=d.n
    a['sparse']=d.n.lt(14)
    a['fit_status']=d.status
    a['IIb_score']=d.IIb
    a['peculiar_score']=d.pec
    a['threshold']=a.survey.map(params[(params.arm=='combined')&(params.horizon==90)].set_index('survey').threshold)
    a['pct']=a.groupby(['survey','year']).score.rank(pct=True,method='average')
    a['zone']=np.select([a.decision.eq('automatic')|a.pct.ge(.99),a.pct.ge(.95)|((a.score-a.threshold).abs()<=.5),a.admission],
                         ['top','near','admitted'],default='below')
    a['stratum']=a[['survey','year','zone','sparse','fit_status']].astype(str).agg('|'.join,axis=1)
    a=allocate(a,SPEC['verification'])
    rng=np.random.default_rng(SPEC['verification']['seed']+1)
    a['token']=[f'R{n:06}' for n in rng.permutation(np.arange(len(a))+1)]
    # Availability is linked only after the draw. Never use historical template votes as labels.
    s=pd.read_csv(D/'per_spectrum.csv',usecols=['sample','name','time','file','sha'])
    s=s[s['sample'].eq('ZTF')&s.time.between(-40,90)]
    a['local_spectra']=a.index.map(s.groupby('name').size()).fillna(0).astype(int)
    a.to_csv(V/'spectral_sampling.csv',index_label='parent')
    a.groupby('stratum').agg(eligible=('draw','size'),sampled=('draw','sum'),pi=('pi','first'),
                               available=('local_spectra',lambda x:int((x>0).sum()))).to_csv(V/'strata.csv')
    spec=s[s.name.isin(a.index[a.draw])].copy()
    spec['token']=spec.name.map(a.token)
    spec.to_csv(V/'acquisition_log.csv',index=False)
    form=a.loc[a.draw,['token']].sort_values('token').copy()
    for col in ['reviewer_one','reviewer_two','qualified_one','qualified_two','independent','blind',
                'spectrum_source','spectrum_sha256','first_type','second_type','adjudicator','adjudicated_type','decision_date']:
        form[col]=''
    form.to_csv(V/'review_template.csv',index=False)
    dump(V/'draw.json',dict(thresholds=sha(W/'thresholds.json'),sampling=sha(V/'spectral_sampling.csv'),
         template=sha(V/'review_template.csv'),design=SPEC['verification'],n=len(a),drawn=int(a.draw.sum())))
    print('Verification',len(a),int(a.draw.sum()),int((a.draw&a.local_spectra.gt(0)).sum()),flush=True)

def design():
    seal=json.loads((V/'draw.json').read_text())
    assert sha(V/'spectral_sampling.csv')==seal['sampling'] and seal['thresholds']==sha(W/'thresholds.json')
    return read(V/'spectral_sampling.csv')

def ipw(sampled,y):
    # Horvitz-Thompson totals and ratio estimates with stratified SRSWOR Taylor intervals.
    if not sampled.draw.all() or not y.index.is_unique or set(y.index)!=set(sampled.index) or y.isna().any():
        raise ValueError('Require complete outcomes for this draw')
    y=y.loc[sampled.index].astype(bool)
    k=sampled.decision.eq('automatic')
    w=sampled.ipw
    def total(mask):return float(w@mask.astype(float))
    out=dict(TP=total(y&k),FP=total(~y&k),FN=total(y&~k),TN=total(~y&~k))
    for name,numer,denom in [('recall',y&k,y),('fpr',~y&k,~y),('precision',y&k,k)]:
        den=total(denom)
        if not den:continue
        ratio=total(numer)/den
        residual=numer.astype(float)-ratio*denom.astype(float)
        strata=sampled.groupby('stratum')
        n=strata.draw_n.first()
        N=strata.stratum_n.first()
        assert (strata.size()==n).all()
        variance=(N*N*(1-n/N)*residual.groupby(sampled.stratum).var().fillna(0)/n).sum()/den**2
        delta=1.96*np.sqrt(variance)
        out[name]=ratio
        out[name+'_lo']=max(0.,ratio-delta)
        out[name+'_hi']=min(1.,ratio+delta)
    return out
def adjudicated(path):
    a=design()
    a=a[a.draw]
    f=pd.read_csv(path,dtype=str,keep_default_na=False).set_index('token')
    if set(f.index)!=set(a.token) or not f.index.is_unique:raise ValueError('Incomplete draw')
    f=f.loc[a.token].apply(lambda col:col.str.strip())
    if not f[['qualified_one','qualified_two','independent','blind']].eq('yes').all().all():
        raise ValueError('Require documented independent, qualified, blinded human review')
    if (f.reviewer_one==f.reviewer_two).any() or f[['reviewer_one','reviewer_two','first_type','second_type','spectrum_source','decision_date']].eq('').any().any():
        raise ValueError('Incomplete review or duplicated reviewer')
    if not f.spectrum_sha256.str.fullmatch('[0-9a-fA-F]{64}').all():raise ValueError('Missing spectral provenance')
    disagreement=f.first_type!=f.second_type
    if (disagreement&(f.adjudicator.eq('')|f.adjudicator.eq(f.reviewer_one)|f.adjudicator.eq(f.reviewer_two)|f.adjudicated_type.eq(''))).any():
        raise ValueError('Unresolved conflicts')
    labels=f.first_type.where(~disagreement,f.adjudicated_type)
    if not labels.isin(['Ibc','Ia','IIb','other_II']).all():raise ValueError('Unresolved label or out-of-scope case')
    y=pd.Series(labels.eq('Ibc').values,index=a.index)
    return ipw(a[a.role.eq('outer')],y[a.role.eq('outer')])
if __name__=='__main__':
    if len(sys.argv)==1:sample()
    else:print(adjudicated(sys.argv[1]))

