"""Late corroboration, event retention and class-specific loss tests, without object identity inputs."""
from early_sources import *
from precision_metrics import baseline,decision,cost_ratio
from sklearn.metrics import average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits

def switches(old,free,physical,expert,prior,ratio,prior_iib,coverage,availability=None):
    # No archival source IDs, labels or years. Relative likelihood terms vanish with no observations.
    q=physical
    def evidence(key):
        a=q[key+'_arn'].values
        b=np.minimum.reduce([q[key+'_salt'].values,q[key+'_plateau'].values,q[key+'_cool'].values+1.])
        return np.tanh((b-a)/4.)
    forced=evidence('signed')
    upper=evidence('bound')
    cool=np.tanh(q.signed_arn_cool.values/4)
    # Relative IIb odds are applied only above training prevalence.
    lift=(expert/(1-expert).clip(.001))/(prior_iib/(1-prior_iib))
    excess=np.maximum(0,np.log(lift))
    score={}
    for name in ['shape','limits','host','both']:
        r=ratio[name]
        score[name]=old*np.power(np.clip(r,.1,10),.25)
    score['forced']=old*np.exp(.5*forced)
    score['censored']=old*np.exp(.5*upper)
    score['transfer']=old*np.exp(-.5*excess)
    score['all']=score['both']*np.exp(.50*forced-.50*excess)
    score['iib']=score['both']*np.exp(.50*forced-.85*excess-.25*np.maximum(cool,0))
    # Alternative cost policy keeps the baseline score except under strong disagreement.
    r=ratio['both']
    corrected=r*np.exp(.5*forced-.5*excess)
    qualified=(lift<=2.)|(cool<0)|(q.bound_arn_cool.values<-.1)
    rescue=np.minimum(free/2,corrected/2)
    score['corroborated']=np.minimum(old,corrected*3)
    score['corroborated_iib']=np.minimum(old,corrected*3)*np.where(qualified,1.,.5)
    score['recover']=np.maximum(score['corroborated'],rescue)
    score['recover_iib']=np.maximum(score['corroborated_iib'],rescue)
    # Continuous second opinions on an externally supplied reference queue.
    weak=coverage
    gate={'legacy':weak,'mild':np.minimum(weak,10*corrected),'moderate':np.minimum(weak,5*corrected),
          'agreement':np.sqrt(weak*10*corrected),'joint':np.minimum(weak,10*np.sqrt(corrected*free)),
          'iib':np.minimum(weak,3/lift),'intensive':np.minimum(weak,2/lift),
          'bound':np.minimum(weak,10*r),'physical':np.minimum(weak,5*r*np.exp(forced))}
    return score,gate

def inputs():
    d=baseline()
    prior=cohort().query("status=='train'").family.value_counts(normalize=True).reindex(['Ia','II','Ibc']).values
    def load(name):
        return pd.read_csv(DEST/f'{name}.csv',index_col='parent',float_precision='round_trip').loc[d.index]
    b=load('final_by_parent')
    fixed=load('pair_all')
    old=load('screen')
    assert b.oid.equals(d.oid)
    return d,b,prior,fixed,old

def tables(d,b,prior,pair,screen):
    q={key:pd.read_parquet(ROOT/f'early_{key}.parquet').loc[d.index] for key in ['fixed','free']}
    fam={key:pd.read_parquet(ROOT/f'families_{key}.parquet').loc[d.index] for key in q}
    risks=pd.read_parquet(ROOT/'risks.parquet').loc[d.index]
    old=b.new_ratio.to_numpy()
    free=pair.free_ratio.to_numpy()
    cover=np.sqrt(pair.fixed_ratio.values*screen.ratio.values)*10
    ref=pd.read_csv(ROOT/'specialist.csv').query("group=='all'").set_index('name').prior
    scores,gates={},{}
    base={'original':d.final.values,'cost':old}
    for mode in ['fixed','free','paired']:
        arms=['fixed','free'] if mode=='paired' else [mode]
        def geo(v):
            return np.exp(np.mean(np.log(np.maximum(1e-10,np.array(v))),axis=0))
        ratios={k:geo([cost_ratio(fam[j][k].values,prior) for j in arms]) for k in ['both','shape','host','limits']}
        risk=np.mean([risks[j+'_transfer'].values for j in arms],axis=0)
        signal=sum([q[j] for j in arms])/len(arms)
        s,g=switches(old,free,signal,risk,prior,ratios,ref['fixed_transfer'],cover)
        for name,v in s.items():scores[mode+'_'+name]=v
        for name,v in g.items():gates[mode+'_'+name]=v
        base[mode+'_ratio']=ratios['both']
        base[mode+'_risk']=risk
    return pd.DataFrame(scores,index=d.index),pd.DataFrame(gates,index=d.index),pd.DataFrame(base,index=d.index)

def report(d,b,scores,gates,base,pair):
    records=[]
    decisions={}
    def add(name,k):
        r=decision(d,k)
        r.update(name=name,cost68=int((b.new_call&k)@d.y),cost55=int((d.old_cost&k)@d.y),
                 fp36=int((b.at36&k)@(1-d.y)),fp63=int((d.old_cut&k)@(1-d.y)))
        for yr in sorted(d.year.unique()):
            y=d.year.eq(yr)
            r['tp'+str(yr)]=int((y&k)@d.y)
            r['fp'+str(yr)]=int((y&k)@(1-d.y))
        decisions[name]=k
        records.append(r)
    add('old_cost',b.new_call)
    add('reference',d.old_cut)
    add('preserved',b.expanded_queue)
    for name,v in scores.items():
        add(name,v>1.)
        records[-1]['AP']=average_precision_score(d.y,v)
    for name,g in gates.items():
        add('filter_'+name,d.old_cut&(g>=1))
        add('extend_'+name,(d.old_cut&(g>=1))|(b.new_call&(pair.free_ratio>2)))
    r=pd.DataFrame(records)
    r.to_csv(ROOT/'calls.csv',index=False)
    pd.DataFrame(decisions,index=d.index).to_parquet(ROOT/'calls.parquet')
    s=[]
    for name,v in scores.items():
        for cap in [20,27,36,47]:
            threshold=np.sort(v[d.y.eq(0)])[::-1][cap]
            s.append(dict(arm=name,budget=cap,**decision(d,v>threshold)))
        s.append(dict(arm=name,budget='any65',**decision(d,v>=np.sort(v[d.y.eq(1)])[::-1][64])))
    post=pd.DataFrame(s)
    post.to_csv(ROOT/'caps.csv',index=False)
    cols=['name','tp','fp','retained','cost68','cost55','IIb','Ia','II_other','sparse','fp36','F1','AP']
    print(r[r.name.isin(['old_cost','reference','preserved'])|r.name.str.startswith('paired_')][cols].round(4).to_string(index=False))
    print('Preserved',flush=True)
    print(r[r.retained==65].sort_values(['fp','tp'],ascending=[True,False]).drop_duplicates(['tp','fp'])[cols].head(7).round(4).to_string(index=False))
    print('Cost alternatives',flush=True)
    print(r[r.name.isin(scores.columns)].sort_values('F1',ascending=False).drop_duplicates(['tp','fp'])[cols].head(9).round(4).to_string(index=False))
    for tag in [20,36,'any65']:
        print(post[post.budget==tag].sort_values(['tp','fp'],ascending=[False,True]).head(1)[['arm','budget','tp','fp','IIb','retained']].to_string(index=False))

def main():
    d,b,prior,pair,screen=inputs()
    s,g,a=tables(d,b,prior,pair,screen)
    assert np.isfinite(s.values).all() and np.isfinite(g.values).all()
    pd.concat({'scores':s,'gates':g,'other':a},axis=1).to_parquet(ROOT/'scores.parquet')
    report(d,b,s,g,a,pair)
    f=pd.read_parquet(ROOT/'forced.parquet')
    u=pd.read_parquet(ROOT/'limits.parquet')
    h=pd.read_parquet(ROOT/'host.parquet').loc[d.index]
    q=pd.DataFrame(dict(label=d.label,kind=np.select([d.y==1,d.label=='SN IIb'],['Ibc','IIb'],default=d.family),
           forced=d.index.isin(f.parent),pre=d.index.isin(f.loc[f.dt<0].parent),haslim=d.index.isin(u.parent),
           risk=a.paired_risk,cool=b.cool_gain,w1=h.w1.notna(),optical=h.gr.notna()),index=d.index)
    print('Coverage',q[['forced','pre','haslim','w1','optical']].sum().to_dict())
    print(q[d.old_cut].groupby('kind').agg({'risk':['size','median'],'cool':'median','pre':'sum','haslim':'sum','optical':'sum','w1':'sum'}).round(4))
    q.to_csv(ROOT/'coverage.csv')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
