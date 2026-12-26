"""Evaluate corroboration from independently fitted observer-frame scores."""
from precision_fusion import *

def confirm(original,primary,blind,matched,alternate,sparse,prior):
    # Every input is a prediction. No access to evaluation years or reference labels.
    c=lambda a:cost_ratio(a,prior)
    free,photo,known=c(blind),c(matched),c(alternate)
    views={'blind':free,'photo':photo,'cross':np.sqrt(free*photo),
           'check':np.sqrt(known*photo),'three':np.cbrt(free*photo*known)}
    old=c(original)
    for method,v in views.items():
        for factor in [2,3,5]:
            gate=v*factor
            yield method+str(factor),np.minimum(primary,gate)
            yield method+str(factor)+'_dense',np.where(sparse,primary,np.minimum(primary,gate))
            yield method+str(factor)+'_protect',np.where(old>1,primary,np.minimum(primary,gate))
        yield method+'_geometric',np.sqrt(primary*v)
        yield method+'_weak',np.cbrt(primary**2*v)

def study():
    d,p,prior,risk=load_data()
    b=pd.read_parquet(DEST/'fusion.parquet').loc[d.index]
    m=read('pair_all',d)
    extra=[prob(d,'blind'),prob(m,'free'),prob(m,'fixed'),d.n.lt(14).values,prior]
    ref=b.current_mild_old.gt(1)
    assert ref.sum()==116
    rows=[]
    scores={}
    def add(tag,s):
        scores[tag]=s
        k=s>1
        u=decision(d,k)
        u.update(arm=tag,lost_cost=int((d.old_cost&~k)@d.y),lost67=int((ref&~k)@d.y),
                 added=int((~ref&k)@d.y),AP=average_precision_score(d.y,s))
        for yr in sorted(d.year.unique()):
            mask=d.year.eq(yr)
            u[f'tp{yr}']=int((k&mask)@d.y)
            u[f'fp{yr}']=int((k&mask).sum()-u[f'tp{yr}'])
        rows.append(u)
    for name in ['current_mild_old','current_mild_majority','templates_plain_majority','combined_mild_majority','mixture_mild_majority']:
        a=b[name].values
        add(name,a)
        for test,s in confirm(p['original'],a,*extra):
            add(name+'__'+test,s)
    v=pd.DataFrame(scores,index=d.index)
    v.to_parquet(DEST/'confirm.parquet')
    # Historical tradeoffs only. These thresholds are never exported to inference.
    envelope=[]
    for name,s in v.items():
        negatives=np.sort(s[d.y==0])[::-1]
        for limit in [20,27,36,49]:
            envelope.append(dict(policy=name,cap=limit,**decision(d,s>negatives[limit])))
    pd.DataFrame(envelope).to_csv(DEST/'confirm_cap.csv',index=False)
    a=pd.DataFrame(rows)
    a['dominated']=[((a.tp>=r.tp)&(a.fp<=r.fp)&((a.tp>r.tp)|(a.fp<r.fp))).any() for r in a.itertuples()]
    a.to_csv(DEST/'confirm.csv',index=False)
    cols=['arm','tp','fp','retained','sparse','IIb','lost_cost','lost67','added','F1']
    for df in [a[~a.dominated],a.query('lost67==0 and tp>67').sort_values('fp').head(8),
               a.query('lost_cost==0 and tp>=67').sort_values('fp').head(8)]:
        print(df.sort_values('fp').drop_duplicates(['tp','fp','lost67'])[cols].round(4).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        study()
