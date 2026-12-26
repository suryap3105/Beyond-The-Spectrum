"""Paired label-stratified bootstrap for retrospective score changes, without model selection or refitting."""
from diagnose import *
def distributions(y,s,n=2500):
    # Use observation multiplicities so all ties enter at a common threshold.
    rng=np.random.default_rng(17122026);nrow=len(y);truth=y==2
    groups=[np.flatnonzero(y==k) for k in range(3)]
    assert all(len(g) for g in groups)
    orders={}
    for name,v in s.items():
        order=np.argsort(-v[:,2],kind='stable')
        last=np.r_[np.diff(v[order,2])!=0,True]
        orders[name]=(order,last,-np.log(np.maximum(v[np.arange(len(y)),y],1e-12)))
    out={name:[] for name in s}
    for m in range(0,n,50):
        u=np.zeros((50,len(y)),np.int16)
        for g in groups:u[:,g]=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=50)
        if not m:u=np.vstack([np.ones((1,len(y)),np.int16),u])
        for name,(order,end,loss) in orders.items():
            w=u[:,order];tp=np.cumsum(w*truth[order],axis=1)[:,end];total=np.cumsum(w,axis=1)[:,end]
            avg=(np.diff(tp,axis=1,prepend=0)*tp/np.maximum(total,1)).sum(axis=1)/truth.sum()
            low=(tp*((total-tp)<=.02*sum(~truth))).max(axis=1)/truth.sum()
            logloss=u@loss/nrow
            out[name].append(np.stack([avg,low,logloss],1))
    return {name:np.concatenate(v) for name,v in out.items()}
def run():
    rows=[];points=[]
    def paired(group,y,s,links):
        vals=distributions(y,s)
        for name,z in vals.items():
            assert abs(z[0,0]-ap(y==2,s[name][:,2]))<1e-9
            for k,metric in enumerate(['AP','low','loss']):
                lo,hi=np.quantile(z[1:,k],[.025,.975])
                points.append(dict(group=group,view=name,metric=metric,estimate=z[0,k],lower=lo,upper=hi))
        for a,b in links:
            for k,metric in enumerate(['AP','low','loss']):
                d=vals[b][:,k]-vals[a][:,k]
                l,r=np.quantile(d[1:],[.025,.975])
                rows.append(dict(group=group,base=a,alternative=b,metric=metric,difference=d[0],lower=l,upper=r))
    a=pd.read_csv(P/'dense_pairs.csv',index_col=0);b=pd.read_csv(P/'spread_pairs.csv',index_col=0)
    assert a.index.equals(b.index) and a.truth.equals(b.truth)
    y=a.truth.map({'Ia':0,'II':1,'Ibc':2}).to_numpy()
    dense={};health=[]
    for w,tag in [(a,'first7'),(b,'spread7'),(a,'all')]:
        dense[tag]=w[[tag+'_p'+c for c in ['Ia','II','Ibc']]].to_numpy()
        d=w[tag+'_decision'].to_numpy();n=len(d)
        assert (d>=0).all()
        health.append(dict(view=tag,median_n=np.median(w.total) if tag=='all' else 7,span7=np.median(w.span7) if tag!='all' else np.nan,
             Ia_recall=np.mean(d[y==0]==0),II_recall=np.mean(d[y==1]==1),Ibc_recall=np.mean(d[y==2]==2),Ibc_FP=sum((y!=2)&(d==2)),
             Ia_Ibc_auc=auc(y[y!=1]==2,(dense[tag][:,2]/(dense[tag][:,0]+dense[tag][:,2]))[y!=1])))
    print(report(health,'dense_detail').round(4).to_string(index=False),flush=True)
    paired('dense',y,dense,[('first7','spread7'),('first7','all'),('spread7','all')])
    h,y,mods,res=load();z=np.load(P/'control_scores.npz');ok=z['ok']
    assert np.array_equal(z['ids'],h.index) and np.array_equal(z['y'],y)
    s={name:z[name][ok] for name in z.files if name not in ('ids','y','ok')}
    for name in ('ordinary','full'):s[name]=mods[name][ok,:3]
    assert all(np.isfinite(x).all() for x in s.values())
    paired('sparse',y[ok],s,[('frozen',name) for name in s if name!='frozen']+[('trees16','trees121')])
    k=report(rows,'paired_intervals')
    report(points,'score_intervals')
    print(k[k.metric=='AP'].round(4).to_string(index=False))
    print(k[(k.metric=='loss')&(k.alternative=='trees121')].round(4).to_string(index=False))
    c=mods['guard'][ok];t=y[ok]
    points=[]
    for name,mask in [('all',np.ones(len(c),bool)),('Ia_Ibc',t!=1),('II_Ibc',t!=0)]:
        score=c[mask,2].copy()
        if name!='all':score/=score+c[mask,0 if name=='Ia_Ibc' else 1]
        target=t[mask]==2;j=np.argsort(-score,kind='stable');last=np.r_[np.diff(score[j])!=0,True]
        tp=np.cumsum(target[j])[last];fp=np.cumsum(~target[j])[last]
        for T,F in zip(tp,fp):points.append(dict(population=name,tp=T,fp=F,pos=sum(target),neg=sum(~target)))
    report(points,'curve_counts')
if __name__=='__main__':run()
