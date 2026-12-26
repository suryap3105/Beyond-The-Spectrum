from model_j import *
from sklearn.metrics import average_precision_score
from inference_f import M
def frontier(y,w,fold,ids,quotas):
    t=y==2;ok=w[:,3]>=0;u=np.flatnonzero(ok)
    a=u[np.argsort(-w[u,2],kind='stable')]
    ends=np.r_[np.diff(w[a,2])!=0,True]
    tp=np.cumsum(t[a])[ends];fp=np.cumsum(~t[a])[ends]
    selected=[]
    for k in range(5):
        q=u[fold[u]==k];jj=np.lexsort((ids[q],-w[q,2]))
        selected.extend(q[jj[:quotas[k]]])
    assert len(selected)==sum(quotas)==21
    pp=.083*tp/sum(t)/(.083*tp/sum(t)+.917*fp/sum(~t))
    return dict(needed=int(min(fp[tp>=50],default=9999)),tp56=int(max(tp[fp<=56],default=0)),tp32=int(max(tp[fp<=32],default=0)),tp70=int(max(tp[pp>=.7],default=0)),tp2=int(max(tp[fp<=.02*sum(~t)],default=0)),queueTP=int(sum(t[selected])),queueFP=int(sum(~t[selected])),joint=int(np.sum((tp>=50)&(fp<=56)&(pp>=.7))))
def main():
    lock();h,Y,sp,ref=load();p=h[sp];t=Y[sp];z=np.load(D/'pred.npz')
    assert np.array_equal(z['ids'],p.index) and sum(t==2)==83 and len(t)==1493
    f=p.fold.to_numpy();quotas=[sum((f==k)&(ref[sp,3]==2)) for k in range(5)]
    exact=lambda n:.05/(.05+.917*n/1410)
    assert exact(32)>=.7 and exact(33)<.7
    print(exact(32),exact(33),exact(56),flush=True)
    visits=csv('visits');c=csv('colors')
    visits=visits.merge(c[['oid','arm','exact','dc','npair']],on=['oid','arm'],validate='1:1')
    v={k:g.set_index('oid').loc[p.index] for k,g in visits.groupby('arm')}
    budget=v['H'].equal180&v['mono'].equal180&v['pair'].equal180
    common=(budget&(v['mono'].idx>=0)&(v['pair'].idx>=0)&(v['H'].idx>=0)).to_numpy()
    costs=[]
    for name,g in v.items():
        assert g.spent.max()<=6 and g.elapsed.max()<=90
        for pop,mask in [('all',np.ones(len(t),bool)),('fixed',budget.to_numpy()),('shared',common)]:
            costs.append(dict(arm=name,pop=pop,n=sum(mask),spent=g.spent[mask].sum(),seconds=g.seconds[mask].sum(),unknown=g.seconds[mask].isna().sum(),pairs=sum(g.exact&mask),Ibc_pairs=sum(g.exact&mask&(t==2)),rates=sum(g.dc.notna()&mask),Ibc_rates=sum(g.dc.notna()&mask&(t==2)),different=sum((g.selected!=v['H'].selected)&mask)))
    table(costs,'cost')
    rows=[];effects=[];front=[];swaps=[];groups=[];gates=[]
    bounds={'recall':(.6,1),'precision_083':(.7,1),'AP':(.65,1),'macro_F1':(.8,1),'loss':(.6,-1),'balanced':(.65,-1),'FPR':(.04,-1),'low':(.6,1)}
    for key in z.files[1:]:
        arm,mode=key.split('__');w=ref.copy();a=z[key];w[sp]=a
        assert np.array_equal(a[:,3]>=0,v[arm if arm in ARMS else 'H'].idx>=0)
        ok=a[:,3]>=0
        np.testing.assert_allclose(a[ok,:3].sum(1),1)
        for name,use in [('sparse',sp),('combined',np.ones(len(h),bool))]:
            r=metrics(Y[use],w[use]);rows.append(dict(key=key,group=name,**r))
            crit={k:bool((r[k]-x)*sign>=0) for k,(x,sign) in bounds.items()}
            assert sum(crit.values())==r['gates'] and (all(crit.values()) and r['supported']==sum(use))==r['passes']
            gates.append(dict(key=key,group=name,**crit,full=r['supported']==sum(use),passed=r['passes']))
        front.append(dict(key=key,**frontier(t,a,f,p.index.to_numpy(str),quotas)))
        old=z['H__base'][:,3];new=a[:,3]
        swaps.append(dict(key=key,gained=sum((new==2)&(old!=2)&(t==2)),lost=sum((new!=2)&(old==2)&(t==2)),extra_false=sum((new==2)&(old!=2)&(t!=2)),removed_false=sum((new!=2)&(old==2)&(t!=2))))
        if arm in ['H','pair','mono']:
            for pop,mask in [('fixed',budget.to_numpy()),('shared',common)]+[('source_'+s,p.source.to_numpy()==s) for s in p.source.unique()]+[('fold_'+str(k),f==k) for k in range(5)]:
                groups.append(dict(key=key,subset=pop,**metrics(t[mask],a[mask])))
    frame=table(rows,'metrics');table(gates,'gates');fr=table(front,'frontier');table(swaps,'changes');table(groups,'slices')
    print(frame[(frame.group=='sparse')&frame.key.str.match('^(H|mono|pair)__(base|B|A|initial|rates)$')][['key','TP','FP','AP','auc_vs_Ia','auc_vs_II','low','macro_F1']].to_string(index=False),flush=True)
    for pop,mask in [('all',np.ones(len(t),bool)),('shared',common),('fixed',budget.to_numpy())]:
        wt=weights(t[mask]);cache={}
        def calc(key):
            if key not in cache:cache[key]=distribution(t[mask],z[key][mask],wt)
            return cache[key]
        pairs=[(a+'__'+m,a+'__base') for a in ['H','pair','mono'] for m in FAM]
        pairs+=[(a+'__B',a+'__'+m) for a in ['H','pair','mono'] for m in ['coverage','initial','rates']]
        if pop=='all':pairs+=[(a+'__'+m,(a if a in ARMS else 'H')+'__base') for a in ['day1','day3','direct','noise','thin_g','thin_r','packet','early','late','dustshift','dilation'] for m in (['A','B'] if a in ARMS else ['B'])]
        pairs+=[('pair__'+m,b+'__'+m) for b in ['H','mono'] for m in ['base','B','initial']]
        pairs+=[('pair__B','H__base'),('mono__B','H__base')]
        for a,b in pairs:
            delta=calc(a)-calc(b);tag=dict(key=a,base=b,pop=pop)
            summary(delta,tag,effects)
            lo,hi=np.quantile(delta[1:,0],[.025,.975])
            effects.append(dict(**tag,endpoint='AP95',level=.95,delta=delta[0,0],lo=lo,hi=hi))
    effects=table(effects,'effects')
    print(effects[(effects['pop']=='all')&effects.key.isin(['H__A','H__B','pair__B'])&(effects.endpoint=='AP95')].to_string(index=False))
    g=frame[frame.group=='sparse'].set_index('key');rank=fr.set_index('key')
    checks=[]
    for m in ['A','B']:
        a='H__'+m;b='H__base'
        u=effects[(effects.key==a)&(effects.base==b)&(effects['pop']=='all')].set_index('endpoint')
        rules=dict(absolute=u.at['AP95','delta']>=.02,evidence=u.at['AP95','lo']>0,previous99=u.at['AP','lo']>0,
             paired_recall=u.at['recall','delta']>=.01 and u.at['recall','lo']>0,
             low=g.at[a,'low']>g.at[b,'low'] and u.at['low','lo']>=-.01,
             rank=rank.at[a,'queueTP']>rank.at[b,'queueTP'],both=all(g.at[a,k]>g.at[b,k] for k in ['auc_vs_Ia','auc_vs_II']),
             calibration=all(u.at[k,'hi']<=v for k,v in [('ECE',.01),('loss',.025),('balanced',.025)]),
             delay=all(g.at[arm+'__'+m,'AP']>g.at[arm+'__base','AP'] for arm in ['day1','day3']))
        checks.append(dict(model=m,**rules,pass_all=all(rules.values())))
    table(checks,'selection')
if __name__=='__main__':main()
