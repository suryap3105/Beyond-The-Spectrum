"""All-enrolled decisions, support-matched ranks, exposure costs and role-blind allocation."""
from common_d import *
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score
from compare_c import effect
def compare():
    check('predictions')
    h=dload('observations');e=dload('verified').loc[h.index]
    h=h.join(e[['case','truth','class_ok','frame_backed','evidence','spectral','registry','strict']])
    y=h.truth.map(B.codes).fillna(-1).to_numpy(int)
    check('packet');t=pd.concat([pd.read_csv(R/f) for f in ['schedules.csv','packet_schedules.csv']]);f={k:a.set_index('object_id').loc[h.index] for k,a in t.groupby('mode')}
    p=U.read(R/'calls.npz')
    add=U.read(R/'packet_calls.npz')
    assert np.array_equal(add['ids'],p['ids'])
    for k in ['modes',*POLS]:p[k]=np.concatenate([p[k],add[k]])
    assert np.array_equal(h.index,p['ids']) and np.array_equal(p['modes'],MODES+['ordinary_packet','guard_packet'])
    assert np.array_equal(y>=0,h.class_ok)
    allrows=np.ones(len(y),bool);sp=~h.quality.to_numpy();known=y>=0
    sec=f['ordinary'].six30.to_numpy()&f['guard'].six30.to_numpy()
    cap=f['ordinary180'].scorable.to_numpy()&f['guard180'].scorable.to_numpy()
    same=f['ordinary'].usable.to_numpy()&f['guard'].usable.to_numpy()
    assert not (f['ordinary'].usable&~f['guard'].usable).any()
    enrolled=h.assigned.to_numpy()
    arms=['ordinary','guard'];dates=h.trigger.to_numpy()
    coverage=[];operating=[];unc=[];paired=[];gate=[];rows=[];changes=[];weighted=[];attr=[]
    cases={'combined':allrows,'strict':h.strict.values,'sparse_strict':sp&h.strict.values,'sparse':sp,'well':~sp,'sparse_equal':sp&sec,'equal':sec,'budget':cap,'sparse_budget':sp&cap,
         'sparse_linked':sp&h.stratum.eq('linked').values,'sparse_unlinked':sp&h.stratum.eq('unlinked').values,
         'sparse_early':sp&(dates<60856),'sparse_late':sp&(dates>=60856),
         'sparse_spectral':sp&h.spectral.values,'spectral':h.spectral.values,'raw_frame':h.frame_backed.values,
         'sparse_raw':sp&h.frame_backed.values,'sparse_packet':sp,'sparse_direct':sp,'direct':allrows,'common':same,'sparse_common':same&sp}
    for group,j in cases.items():
        modes=['ordinary180','guard180'] if group.endswith('budget') else (['ordinary_direct','guard_direct'] if group.endswith('direct') else arms)
        if group=='sparse_packet':modes=['ordinary_packet','guard_packet']
        ref,m=modes
        for name,b in [('all',j),('labeled',j&known),('Ibc',j&(y==2)),('unknown',j&~known)]:
            if not b.any():continue
            for mode in modes+(['full'] if group in ['sparse','combined'] else []):
                z=f[mode].loc[b]
                attr.append(dict(group=group,stratum=name,mode=mode,n=len(z),usable=sum(z.usable),paired=sum(z.paired),repeat=sum(z.repeat),
                    precise=sum(z.precise_repeat),spent=sum(z.spent),censored=sum(z.censored),known=sum(z.known),
                    hours=z.seconds.sum()/3600 if z.known.all() else np.nan))
            if group in ['sparse','combined','sparse_equal','sparse_budget','sparse_direct','sparse_packet','sparse_spectral'] and name in ['all','Ibc','labeled']:
                for col in ['repeat','precise_repeat','usable']:
                    d=f[m][col].to_numpy(int)-f[ref][col].to_numpy(int)
                    v=effect(y,d,b,group,ref,m,'both',col)
                    if v['lost']+v['gained']:v['paired_exact_p']=binomtest(v['gained'],v['lost']+v['gained']).pvalue
                    coverage.append(dict(stratum=name,**v))
        b=j&known
        if not b.any():continue
        for pol in POLS:
            q=dict(zip(p['modes'],p[pol]))
            for mode in modes+(['full'] if group in ['combined','sparse','spectral','sparse_spectral'] else []):
                v=q[mode];dec=v[:,3]
                d=U.metric(y[b],v[b])
                hrs=f[mode].seconds.loc[b].sum()/3600 if f[mode].known.loc[b].all() else np.nan
                rows.append(dict(group=group,policy=pol,mode=mode,hours=hrs,tph=d['TP']/hrs if hrs else np.nan,
                     fph=d['FP']/hrs if hrs else np.nan,**d))
                if group in ['sparse','combined','spectral','sparse_spectral'] and 'AP' in d:
                    for k,ok in U.evaluate(d).items():
                        gate.append(dict(group=group,mode=mode,policy=pol,metric=k,value=d[k],passed=ok,coverage=d['coverage'],n=sum(b),Ibc=sum(b&(y==2))))
                if group in ['sparse','combined','sparse_equal','sparse_budget']:
                    w=1/h.probability.to_numpy();valid=b&(dec>=0)
                    tru=b&(y==2);neg=b&(y!=2)
                    wrec=w[tru&(dec==2)].sum()/w[tru].sum() if tru.any() else np.nan
                    wfpr=w[neg&(dec==2)].sum()/w[neg].sum() if neg.any() else np.nan
                    wap=average_precision_score(y[valid]==2,v[valid,2],sample_weight=w[valid]) if (y[valid]==2).any() else np.nan
                    weighted.append(dict(group=group,mode=mode,policy=pol,recall=wrec,FPR=wfpr,AP=wap))
            diff=(q[m][:,3]==2).astype(int)-(q[ref][:,3]==2)
            for label,k in [('recall',b&(y==2)),('FPR',b&(y!=2))]:
                if k.sum()==0:continue
                res=effect(y,diff,k,group,ref,m,pol,label)
                n=res['lost']+res['gained'];res['paired_exact_p']=binomtest(res['gained'],n).pvalue if n else 1.
                unc.append(res)
            common=b&(q[ref][:,3]>=0)&(q[m][:,3]>=0)
            if len(set(y[common]))==3 and group in ['combined','sparse','sparse_equal','sparse_budget','sparse_direct','sparse_packet','spectral','sparse_spectral','equal']:
                for a in U.H.draws(y,q,common,group,modes,False):paired.append(dict(n=sum(common),Ibc=sum(common&(y==2)),policy=pol,**a))
            if group in ['combined','sparse']:
                for mode in arms:
                    select=j&(enrolled==mode);b1=select&known;z=f[mode].loc[select]
                    count=dict(n=len(z),repeats=sum(z.repeat),usable=sum(z.usable),labeled=sum(b1))
                    d=U.metric(y[b1],q[mode][b1]) if b1.any() else {}
                    operating.append(dict(group=group,policy=pol,assigned=mode,**count,**d))
            if group=='sparse':
                for i in np.flatnonzero(b):
                    changes.append(dict(object_id=h.index[i],policy=pol,truth=h.truth.iloc[i],old=q[ref][i,3],new=q[m][i,3],
                         old_repeat=f[ref].repeat.iloc[i],new_repeat=f[m].repeat.iloc[i],evidence=h.evidence.iloc[i]))
    for name,v in [('metrics',rows),('gates',gate),('coverage',attr),('assignments',operating),('paired_coverage',coverage),
               ('paired_operating',unc),('paired_ranking',paired),('weighted',weighted),('changes',changes)]:
        pd.DataFrame(v).to_csv(R/(name+'.csv'),index=False)
    extra=[];sy=e.secondary_truth.map(B.codes).fillna(-1).to_numpy(int)
    for group,j in [('sparse',sp),('combined',allrows)]:
        for pol in POLS:
            for arm,v in zip(MODES,p[pol]):
                mask=j&(sy>=0)
                extra.append(dict(group=group,policy=pol,mode=arm,**U.metric(sy[mask],v[mask])))
    pd.DataFrame(extra).to_csv(R/'single_source.csv',index=False)
    a=pd.DataFrame(rows)
    print(a[a.group.isin(['combined','sparse','sparse_spectral'])][['group','policy','mode','enrolled','supported','Ibc','TP','FP','recall','AP','gates']].round(4).to_string(index=False))
    print(pd.DataFrame(attr).query("group=='sparse' and stratum in ['all','Ibc']").to_string(index=False))
if __name__=='__main__':compare()
