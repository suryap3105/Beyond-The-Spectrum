"""Paired descriptive comparisons of existing predictions. No optimization or new calls."""
from metrics import *
from scipy.stats import binomtest
def run():
    v,_=outer()
    d=pd.read_csv(VAL/'parent_outcomes.csv',index_col='parent')
    assert d.index.equals(v.index)
    pairs=[];aucs=[]
    rng=np.random.default_rng(29731)
    for period,q in [('2021-23',d[d.block.eq('2021-23')]),('2024+',d[d.year>=2024]),('all_outer',d)]:
        common={**config(),**cohort(period,q,q.y)}
        for category,s in [('Ibc',q.y),('controls',~q.y),('sparse Ibc',q.y&q.n.lt(14)),('IIb',q.kind.eq(2)),('pec',q.kind.eq(3))]:
            for first,second in [('combined','physical'),('combined','combined_blind'),('physical','physical_blind')]:
                for endpoint in ['admission','automatic']:
                    a,b=[q.loc[s,k+'_admit'] if endpoint=='admission' else q.loc[s,k+'_call'].eq('automatic') for k in (first,second)]
                    u=int((a&~b).sum());w=int((b&~a).sum())
                    row=dict(**common,category=category,n=len(a),first=first,second=second,endpoint=endpoint,
                             first_only=u,second_only=w,both=int((a&b).sum()),neither=int((~a&~b).sum()),
                             difference=(u-w)/len(a),exact_p=binomtest(u,u+w).pvalue if u+w else 1.)
                    # Parent bootstrap on paired categorical outcomes
                    draws=rng.multinomial(len(a),np.array([u,w,len(a)-u-w])/len(a),10000)
                    row['difference_lo'],row['difference_hi']=np.quantile((draws[:,0]-draws[:,1])/len(a),[.025,.975])
                    pairs.append(row)
        for cat,k in [('IIb',2),('pec',3)]:
            for name,feature in [('temporal',cat),('physical','phy_'+cat),('combined Ibc score','combined')]:
                z=q[q.kind.isin([1,k])&q[feature].notna()].copy()
                x=z.loc[z.kind.eq(k),feature].to_numpy()
                y=z.loc[z.kind.eq(1),feature].to_numpy()
                if feature=='combined':x,y=-x,-y
                dif=x[:,None]-y[None,:]
                a=(dif>0)+.5*(dif==0)
                # Two independent samples of parents, sampled with replacement within class
                b=rng.multinomial(len(x),np.ones(len(x))/len(x),5000)/len(x)
                c=rng.multinomial(len(y),np.ones(len(y))/len(y),5000)/len(y)
                lo,hi=np.quantile(((b@a)*c).sum(axis=1),[.025,.975])
                aucs.append(dict(**common,task=cat,arm=name,n_target=len(x),ibc_support=len(y),auc=a.mean(),lo=lo,hi=hi))
    pd.DataFrame(pairs).to_csv(VAL/'paired.csv',index=False)
    pd.DataFrame(aucs).to_csv(VAL/'rival_auc.csv',index=False)
    print(pd.DataFrame(aucs).query("period=='all_outer'")[['task','arm','n_target','ibc_support','auc','lo','hi']])
if __name__=='__main__':run()
