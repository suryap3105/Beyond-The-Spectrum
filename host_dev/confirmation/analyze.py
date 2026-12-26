"""The only primary tests are the prespecified sequence. All other estimates descriptive."""
from confirmation.lock import *
from scipy.stats import norm
def ratio(a,b):
    with np.errstate(all='ignore'):return np.where(np.asarray(b)>0,np.divide(a,b),np.nan)
def wil(x,n,alpha=.05):
    if n==0:return np.nan,np.nan
    z=norm.ppf(1-alpha/2)
    p=x/n
    u=(x+z*z/2)/(n+z*z)
    e=z*np.sqrt(x*(1-p)+z*z/4)/(n+z*z)
    return max(0,u-e),min(1,u+e)
def bounds(x):
    v=x[1:][np.isfinite(x[1:])]
    return np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
def env(x,r,b,n):
    pl,ph=wil(x,r,.025);bl,bh=wil(b,n,.025)
    return float(ratio(pl,bh)),float(ratio(ph,bl))
def test(x,m=1):
    t=x[0]
    d=x[1:]-t
    if not np.isfinite(x).all() or np.ptp(d)==0:return dict(delta=t,lower=None,upper=None,p=None)
    l,h=t-np.quantile(d,[1-.025/m,.025/m])
    p=(1+np.sum(abs(d)>=abs(t)))/(1+len(d))
    return dict(delta=t,lower=l,upper=h,p=p)
def main():
    register()
    rec=verify(C/'lock');outcome=verify(C/'outcomes')
    q=pd.read_parquet(C/'lock/scores.parquet')
    ungated=pd.read_parquet(C/'lock/ungated.parquet')
    truth=pd.read_csv(C/'outcomes/labels.csv')
    assert q.parent.equals(truth.parent) and truth.idx.equals(q.idx)
    bundle=np.load(C/'lock/memberships.npz')
    sample=bundle['sample']
    arms=rec['arms']
    picks={(a,k):bundle[a+'_'+str(k)] for a in arms for k in K}
    assert set(sample[0])==set(q.index)
    scopes={'pooled':np.ones(len(q),bool)}
    for y in YRS:scopes[str(y)]=(q.year==y).to_numpy()
    for v in sorted(q.source.unique()):scopes['pipeline '+v]=q.source.eq(v).to_numpy()
    scopes.update(sparse=q['sparse'].to_numpy(),non_sparse=~q['sparse'].to_numpy())
    if 'hosted' in q:
        scopes.update(hosted=q.hosted.to_numpy(),unassociated=~q.hosted.to_numpy(),apparent_hostless=q.host_status.eq('apparent_hostless').to_numpy())
    types=truth.kind.to_numpy()
    yes=types==1
    rows=[];pairs=[];rates=[];support=[]
    best=read(C/'selection.json')['best']
    gates={}
    for s,flag in scopes.items():
        n=flag[sample].sum(1)
        ib=(flag&yes)[sample].sum(1)
        base=ratio(ib,n)
        r=dict(scope=s,n=n[0],ibc=ib[0],controls=n[0]-ib[0],prevalence=base[0])
        r['low'],r['high']=wil(ib[0],n[0])
        for col in ['admit','sparse','support','pass_all']:
            for tag,mask in [('',flag),('_ibc',flag&yes)]:
                c=col+tag
                r[c]=int((mask&q[col].to_numpy()).sum())
                r[c+'_lo'],r[c+'_hi']=wil(r[c],mask.sum())
        rates.append(r)
        for a in arms:
            m=flag&q.admit.to_numpy()
            support.append(dict(scope=s,arm=a,n=flag.sum(),scored=int((flag&ungated[a].notna()).sum()) if a in ungated else None,
                admitted=m.sum(),rankable=(m&q[a].notna()).sum(),unranked_admitted=(m&q[a].isna()).sum(),
                ibc=ib[0],ibc_rankable=(m&yes&q[a].notna()).sum()))
        for k in K:
            vals={}
            for a in arms:
                ix=picks[a,k]
                mask=(ix>=0)&flag[ix]
                rev=mask.sum(1)
                cls=types[ix]
                tp=(mask&(cls==1)).sum(1)
                prec=ratio(tp,rev)
                data=dict(reviews=rev,tp=tp,fp=rev-tp,precision=prec,recall=ratio(tp,ib),enrichment=ratio(prec,base))
                for i,label in [(0,'other_Ia'),(2,'IIb'),(3,'peculiar_Ia'),(4,'other_II'),(-1,'unknown')]:
                    data[label]=(mask&(cls==i)).sum(1)
                data['Ia']=data['other_Ia']+data['peculiar_Ia']
                assert np.array_equal(data['fp'],data['Ia']+data['other_II']+data['IIb']+data['unknown'])
                vals[a]=data
                row=dict(scope=s,k=k,arm=a,n=n[0],ibc=ib[0])
                for key,v in data.items():
                    lo,hi=bounds(v)
                    if key=='precision':lo,hi=wil(tp[0],rev[0])
                    if key=='recall':lo,hi=wil(tp[0],ib[0])
                    if key=='enrichment':lo,hi=env(tp[0],rev[0],ib[0],n[0])
                    row[key]=v[0];row[key+'_lo']=lo;row[key+'_hi']=hi
                rows.append(row)
                if s=='pooled' and k==25 and a=='P0':
                    gates['a']=dict(estimate=float(row['enrichment']),lower=row['enrichment_lo'],upper=row['enrichment_hi'],
                        passed=bool(row['enrichment_lo']>5 and not outcome['unknown']))
            for ref in dict.fromkeys(['P0','SP',best]):
                for a in arms:
                    if a==ref:continue
                    r=dict(scope=s,k=k,arm=a,ref=ref,n=n[0],ibc=ib[0])
                    for key in vals[a]:
                        d=vals[a][key]-vals[ref][key]
                        r[key]=d[0];r[key+'_lo'],r[key+'_hi']=bounds(d)
                    pairs.append(r)
            if k==25 and s=='pooled':
                gates.update(b=dict(open=False,arm=best),c=dict(open=False))
                if gates['a']['passed']:
                    b=test(vals['P0']['tp']-vals[best]['tp'])
                    passed=bool(b['p'] is not None and b['p']<.05 and b['lower']>0)
                    gates['b']=dict(open=True,arm=best,passed=passed,**b)
                    if b['p'] is not None:
                        c={arm:test(vals[arm]['tp']-vals['P0']['tp'],3) if arm in arms else {'p':None} for arm in ['H1','H2','H3']}
                        prev=0
                        for i,key in enumerate(sorted(c,key=lambda k:c[k]['p'] if c[k]['p'] is not None else 1)):
                            x=c[key]
                            if x['p'] is None:continue
                            prev=max(prev,min(1,(3-i)*x['p']))
                            x.update(holm=prev,passed=bool(passed and prev<.05 and x['lower']>0))
                        gates['c']=dict(open=True,confirmatory=passed,tests=c)
    out=C/'results';out.mkdir()
    save(out/'testing.json',gates)
    for key,table in [('population',rates),('availability',support),('queues',rows),('paired',pairs)]:write(out/(key+'.csv'),pd.DataFrame(table))
    members=pd.read_csv(C/'lock/queues.csv').merge(truth[['idx','label','kind','parent']],on='idx',validate='m:1')
    write(out/'members.csv',members)
    seal(out,comparisons=len(pairs),estimates=len(rows),denominator=len(q),draws=len(sample)-1)
    print(gates)
    v=pd.DataFrame(rows)
    print(v[(v.scope=='pooled')&(v.k==25)][['arm','n','ibc','reviews','tp','tp_lo','tp_hi','enrichment','enrichment_lo','enrichment_hi','IIb','peculiar_Ia','other_Ia','other_II']].to_string(index=False))
if __name__=='__main__':main()
