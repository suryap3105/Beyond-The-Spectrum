"""Validation and pairwise uncertainty for the paper diagnostics. Run after analysis scripts."""
from diagnose import *
from scipy.stats import rankdata
import re,hashlib,json
def intervals(y,s,inds):
    # No ties broken arbitrarily. AUC is the probability of outranking a control, with half credit for ties.
    rng=np.random.default_rng(17122026);pos=y==2
    n=pos.sum();m=sum(~pos)
    wp=rng.multinomial(n,np.full(n,1/n),size=2500)
    wn=rng.multinomial(m,np.full(m,1/m),size=2500)
    dist={};tail={}
    for key,p in s.items():
        score=p[:,2]/(p[:,inds]+p[:,2]);delta=score[pos,None]-score[~pos][None,:]
        win=(delta>0).astype(float)+.5*(delta==0)
        assert np.isclose(win.mean(),auc(pos,score))
        dist[key]=np.r_[win.mean(),((wp@win)*wn).sum(1)/(n*m)]
        # Pairwise recall at a 2% error budget including all ties at a threshold.
        order=np.argsort(-score,kind='stable')
        ends=np.r_[np.diff(score[order])!=0,True]
        parts=[]
        for k in range(0,len(wp),50):
            w=np.zeros((50,len(y)),np.int16)
            w[:,pos]=wp[k:k+50];w[:,~pos]=wn[k:k+50]
            if k==0:w=np.vstack([np.ones((1,len(y)),np.int16),w])
            cum=np.cumsum(w[:,order]*pos[order],axis=1)[:,ends]
            bad=np.cumsum(w[:,order]*(~pos[order]),axis=1)[:,ends]
            parts.append((cum*(bad*50<=m)).max(axis=1)/n)
        tail[key]=np.concatenate(parts)
        from controls import low
        assert abs(tail[key][0]-low(pos,score))<1e-10
    return dist,tail
def ci(tag,key,a):return dict(sample=tag,contrast=key,AUC_or_difference=a[0],lo=np.quantile(a[1:],.025),hi=np.quantile(a[1:],.975))
def run():
    h,y,m,r=load();p=m['guard'];ok=p[:,3]>=0
    t=pd.read_csv(P/'confusion.csv',index_col=0);assert t.values.sum()==1493
    assert t.to_numpy().tolist()==[[1122,17,8,18],[197,35,4,9],[63,9,9,2]]
    assert (p[ok,:3].argmax(1)==2).sum()==35
    w=np.load(P/'control_scores.npz');assert np.array_equal(w['ids'],h.index)
    rows=[];tails=[]
    for i,label in enumerate(['Ia','II']):
        j=ok&((y==i)|(y==2))
        v,tailscores=intervals(y[j],{k:w[k][j] for k in ('frozen','trees121')},i)
        tailscores['trees121−frozen']=tailscores['trees121']-tailscores['frozen']
        tails.extend(ci('sparse '+label+' vs Ibc',k,d) for k,d in tailscores.items())
        v['trees121−frozen']=v['trees121']-v['frozen']
        rows.extend(ci('sparse '+label+' vs Ibc',k,d) for k,d in v.items())
    a=pd.read_csv(P/'dense_pairs.csv',index_col=0);b=pd.read_csv(P/'spread_pairs.csv',index_col=0)
    q=np.load(P/'matched_scores.npz');t=q['y']
    assert a.index.equals(b.index) and np.array_equal(q['ids'],a.index) and set(h.index).isdisjoint(a.index)
    assert np.array_equal(a.truth.map({'Ia':0,'II':1,'Ibc':2}),t)
    assert (a.total>=10).all() and (b.span7>=a.span7-1e-7).all()
    for kind in ['frozen','matched']:
        views={}
        for key,df in [('first7',a),('spread7',b),('all',a)]:
            v=df[[key+'_p'+c for c in ['Ia','II','Ibc']]].values if kind=='frozen' else q[key]
            assert np.allclose(v.sum(1),1)
            views[key]=v
            z=pd.read_csv(P/('matched_controls.csv' if kind=='matched' else ('spread_comparison.csv' if key=='spread7' else 'dense_comparison.csv')))
            assert np.isclose(ap(t==2,v[:,2]),z[z['view'].eq(key)].AP.iloc[0])
        for i,label in enumerate(['Ia','II']):
            j=t!=1-i
            d,tailscores=intervals(t[j],{key:v[j] for key,v in views.items()},i)
            tailscores['spread−first']=tailscores['spread7']-tailscores['first7']
            tailscores['all−first']=tailscores['all']-tailscores['first7']
            tails.extend(ci(kind+' dense '+label+' vs Ibc',k,v) for k,v in tailscores.items())
            d['spread−first']=d['spread7']-d['first7'];d['all−first']=d['all']-d['first7']
            rows.extend(ci(kind+' dense '+label+' vs Ibc',k,v) for k,v in d.items())
    pd.DataFrame(tails).rename(columns={'AUC_or_difference':'recall_02_or_difference'}).to_csv(P/'pairwise_tail.csv',index=False)
    z=report(rows,'pairwise_intervals')
    print(z.iloc[:14].round(4).to_string(index=False))
    for f in P.glob('*.md'):
        for u in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf-8')):
            assert u.startswith('https://') or (P/u).is_file(),u
    for name in ['v101_102e','v101_102c','v104c','v102s','v101s']:
        a=root/name/'reproduction.json'
        if not a.exists():continue
        d=json.loads(a.read_text()).get('sha256',{})
        for k,expected in d.items():
            if Path(k).name not in ['calls.npz','repair_oof.npz','replay_inputs.npz','joint_parents.csv','schedules.csv','streams.joblib','curves.joblib','limits.joblib']:continue
            f=root/k
            if f.is_file():assert hashlib.sha256(f.read_bytes()).hexdigest()==expected,k
    print('All checks passed')
if __name__=='__main__':run()
