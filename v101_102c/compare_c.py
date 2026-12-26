"""Assess decisions and costs separately from common-support probability comparisons."""
from schedule_c import *
def effect(y,d,mask,group,ref,mode,policy,metric):
    z=d[mask].astype(int);k=y[mask]
    r=np.random.default_rng(102204)
    vals=np.zeros(1000)
    for c in np.unique(k):
        v=z[k==c];vals+=r.choice(v,(1000,len(v))).sum(1)
    l,u=np.quantile(vals/len(z),[.025,.975])
    return dict(group=group,reference=ref,key=mode,metric=metric,policy=policy,n=len(z),lost=sum(z<0),gained=sum(z>0),
                delta=z.mean(),lower=l,upper=u,level=.95)
def run():
    h,u=cohort();n=len(h);f=df(R/'streams.csv');s=df(R/'schedules.csv');p=U.read(R/'calls.npz')
    assert np.array_equal(f.index,p['ids']) and np.array_equal(h.index,f.index[:n])
    s={k:v.loc[f.index] for k,v in s.groupby('mode')}
    q=df(R/'corrected.csv')
    y=h.truth.map(B.codes).to_numpy(int);hist=F.history();sp=~hist.quality.to_numpy()
    yy=hist.truth.map(B.codes).to_numpy(int)
    orig=U.read(A/'results/heldout.npz')
    assert np.array_equal(orig['ids'],hist.index)
    rows=[];coverage=[];paired=[];costs=[];gates=[];enrolled=[];tests=[]
    subsets={'sparse':h.index,'Ibc':h.index[y==2],'unresolved':f.index[f.population.eq('unresolved')],
             'primary':q.index[~q.delayed],'primary_Ibc':q.index[~q.delayed&q.truth.eq('Ibc')],
             'training_Ibc':q.index[~q.delayed&q.truth.eq('Ibc')&q.role.eq('train')],'delayed':q.index[q.delayed]}
    for mode,t in s.items():
        for name,index in subsets.items():
            g=t.loc[index];v=g[g.scorable]
            a={key:v[key].sum() for key in ['spent','censored','measured','both','paired','repeat','precise_repeat','usable','known','six30','skips']}
            coverage.append(dict(mode=mode,group=name,n=len(g),scorable=len(v),excluded=len(g)-len(v),**a,
                usable_repeat=sum(v.usable&v.repeat),anchor=v.anchor.notna().sum(),complete_six=sum(v.spent==6)))
    pd.DataFrame(coverage).to_csv(R/'coverage.csv',index=False)
    def allof(arms,key):return np.all([s[m][key].to_numpy()[:n] for m in arms],axis=0)
    main=allof(MAIN,'usable');all6=allof(MAIN,'six30')
    timed=[m+'180' for m in MAIN];timeok=allof(timed,'scorable')
    masks={'enrolled':np.ones(n,bool),'common':main,'equal180':all6,'equal180_common':all6&main,
           'known':allof(MAIN,'known'),'budget':timeok,'budget_common':timeok&allof(timed,'usable'),
           'all_four_budget':allof(timed+['single180'],'scorable'),'all_four_equal':allof(MAIN+['single'],'six30'),
           'BTSbot':h.source.eq('BTSbot').values,'ALeRCE':h.source.eq('ALeRCE').values,
           'early':h.year.lt(2022).values,'recent':h.year.ge(2022).values}
    assert not (s['ordinary'].usable&~s['guard'].usable).any()
    assert not (s['ordinary_direct'].usable&~s['guard_direct'].usable).any()
    masks['guard_equal']=allof(['ordinary','adaptive','guard'],'six30')
    masks['guard_budget']=allof(['ordinary180','adaptive180','guard180'],'scorable')
    masks['guard_common']=allof(['ordinary','adaptive','guard'],'usable')
    masks['guard_compare']=allof(['ordinary','guard'],'usable')
    for suf in ['_direct','_packet','30']:
        masks['common'+suf]=allof(['ordinary'+suf,'adaptive'+suf],'usable')
    masks['common_gaps']=allof([*MAIN,'gap3','gap7','gap10','complement'],'usable')
    pd.DataFrame(masks,index=h.index).to_csv(R/'comparison_masks.csv')
    for pol in POLS:
        pred={m:v[:n] for m,v in zip(p['modes'],p[pol])}
        np.testing.assert_allclose(pred['full'],orig[pol+'__fixed_full'][sp],atol=1.e-9,rtol=0)
        for i,m in enumerate(MODES):
            for late in [False,True]:
                a=q[q.role.eq('test')&q.delayed.eq(late)]
                b=f.index.get_indexer(a.index);assert min(b)>=n
                tests.append(dict(policy=pol,mode=m,delayed=late,**U.metric(a.truth.map(B.codes).to_numpy(int),p[pol][i,b])))
            combined=orig[pol+'__fixed_full'].copy();combined[sp]=pred[m]
            for group,truth,v in [('combined',yy,combined),('sparse',y,pred[m])]:
                d=U.metric(truth,v)
                for k,ok in U.evaluate(d).items():gates.append(dict(policy=pol,mode=m,group=group,metric=k,passed=ok,value=d[k],full_support=d['coverage']==1))
                if group=='combined':rows.append(dict(group=group,policy=pol,mode=m,**d))
        for group,j in masks.items():
            modes=MODES
            if group in ['budget','budget_common']:modes=timed
            elif group=='all_four_budget':modes=timed+['single180']
            elif group=='all_four_equal':modes=MAIN+['single']
            elif group in ['equal180','equal180_common','known','common']:modes=MAIN
            elif group=='guard_budget':modes=['ordinary180','adaptive180','guard180']
            elif group in ['guard_equal','guard_common','guard_compare']:modes=['ordinary','adaptive','guard']
            elif group.startswith('common') and group!='common_gaps':
                suf=group[6:];modes=['ordinary'+suf,'adaptive'+suf]
            elif group=='common_gaps':modes=MAIN+['gap3','gap7','gap10','complement']
            if not any(y[j]==2):continue
            for m in modes:
                v=pred[m];d=U.metric(y[j],v[j])
                rows.append(dict(group=group,policy=pol,mode=m,**d))
                if group in ['equal180','known','budget','all_four_equal','all_four_budget','guard_equal','guard_budget']:
                    a=s[m].iloc[:n].loc[j];assert a.known.all()
                    hours=a.seconds.sum()/3600
                    costs.append(dict(group=group,policy=pol,mode=m,hours=hours,visits=a.spent.sum(),per_parent=a.seconds.mean(),repeats=sum(a.repeat),
                         TP_per_hour=d['TP']/hours,FP_per_hour=d['FP']/hours,repeats_per_hour=sum(a.repeat)/hours,**d))
        for group,arms in [('guard_compare',['ordinary','guard']),('guard_common',['adaptive','guard']),('common',MAIN),('common',['reserve','adaptive']),('equal180_common',MAIN),('budget_common',timed),
                   ('common_gaps',['ordinary','gap3','gap7','gap10','complement']),('common_direct',['ordinary_direct','adaptive_direct']),
                   ('common_packet',['ordinary_packet','adaptive_packet']),('common30',['ordinary30','adaptive30'])]:
            j=masks[group]
            for v in U.H.draws(y,pred,j,group,arms,False):paired.append(dict(policy=pol,n=sum(j),Ibc=sum(j&(y==2)),**v))
        for group,arms in [('guard_equal',['ordinary','guard']),('guard_budget',['ordinary180','guard180']),('enrolled',['adaptive','guard']),('enrolled',MAIN+['guard']+['single','gap3','gap7','gap10','complement']),('enrolled',['reserve','adaptive']),
                    ('equal180',MAIN),('budget',timed),('enrolled',['ordinary_direct','adaptive_direct']),
                    ('enrolled',['ordinary_packet','adaptive_packet']),('enrolled',['ordinary30','adaptive30'])]:
            j=masks[group];ref=arms[0]
            for m in arms[1:]:
                d=(pred[m][:,3]==2).astype(int)-(pred[ref][:,3]==2)
                for key,b in [('recall',y==2),('FPR',y!=2)]:enrolled.append(effect(y,d,j&b,group,ref,m,pol,key))
                if pol==POLS[0]:
                    for k in ['repeat','precise_repeat','usable']:
                        d=s[m][k].to_numpy(int)[:n]-s[ref][k].to_numpy(int)[:n]
                        enrolled.append(effect(y,d,j,group,ref,m,'both',k))
                        if k=='repeat':enrolled.append(effect(y,d,j&(y==2),group,ref,m,'both','repeat_Ibc'))
    for name,data in [('schedule_metrics',rows),('schedule_gates',gates),('schedule_test',tests),('paired_ranks',paired),
                      ('paired_enrolled',enrolled),('integration',costs)]:pd.DataFrame(data).to_csv(R/(name+'.csv'),index=False)
    print(pd.DataFrame(rows).query("group=='enrolled' and mode in ['full','ordinary','reserve','adaptive','complement']")[['policy','mode','TP','FP','supported','AP','low','gates']].round(4).to_string(index=False))
if __name__=='__main__':run()
