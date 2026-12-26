"""Conditional uncertainty on fixed predictions. Ties are indivisible."""
from repair.common import *
from evaluate import counts,ap_batch,yield_batch
from scipy.special import logit,expit
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score
from statsmodels.stats.multitest import multipletests
import json
main_arms=['Villar','OANet','fusion']
arms=main_arms+['morph','colour','observing','physical','brightness','coverage','cadence','missing',
                'colour_control','no_process','prior','platt','isotonic','temperature','fit_cal','density_cal']
def metrics(d,arm,eligible=None):
    y=d.y.values
    s=d[arm].values
    choose=np.zeros(len(y),bool)
    ties=0
    years=d.year.values
    ok=np.ones(len(y),bool) if eligible is None else np.asarray(eligible)
    for yr in np.unique(years):
        mask=(years==yr)&ok
        choose[mask]=rank(s[mask])<=10
        ties+=min(10,mask.sum())-choose[mask].sum()
    B=(y-s)**2
    z=np.clip(s,1e-7,1-1e-7)
    L=-y*np.log(z)-(1-y)*np.log1p(-z)
    bins=np.minimum(9,(10*s).astype(int))
    ece=abs(np.bincount(bins,weights=y-s)).sum()/len(y)
    inter=slope=np.nan
    if 0<y.sum()<len(y) and np.ptp(z)>0:
        x=np.c_[np.ones(len(y)),logit(z)]
        def fun(q):
            h=x@q
            return np.sum(np.logaddexp(0,h)-y*h),x.T@(expit(h)-y)
        opt=minimize(fun,[0.,1.],jac=True,method='BFGS')
        if opt.success and abs(opt.x).max()<30:inter,slope=opt.x
    hits=int(y[choose].sum())
    return dict(n=len(y),positive=y.sum(),model=arm,brier=B.mean(),log_loss=L.mean(),
        ap=average_precision_score(y,s) if y.sum() else np.nan,mean=s.mean(),rate=y.mean(),ece=ece,
        intercept=inter,slope=slope,hits=hits,selected=choose.sum(),false=choose.sum()-hits,
        recall=hits/y.sum() if y.sum() else np.nan,precision=hits/choose.sum() if choose.sum() else np.nan,
        unused=10*len(np.unique(years))-choose.sum(),tie_loss=ties,eligible=ok.sum(),coverage=ok.mean())

def paired(g,survey):
    y=g.y.values
    years=g.year.values
    rng=np.random.default_rng(901)
    pred={k:g[k].values for k in main_arms}
    b={k:[] for k in main_arms}
    for _ in range(40):
        w=counts(rng,years,100)
        for k,s in pred.items():
            b[k].append(np.c_[w@((y-s)**2)/len(y),ap_batch(y,s,w),yield_batch(y,s,years,w),
                w@(-y*np.log(np.clip(s,1e-7,1))-(1-y)*np.log(np.clip(1-s,1e-7,1)))/len(y)])
    dt=pd.to_datetime(g.start,unit='D',origin='1858-11-17').dt.month
    cluster=pd.factorize(g.year*100+dt)[0]
    cw=counts(rng,np.array([years[cluster==i][0] for i in np.unique(cluster)]),4000)
    out=[];influence=[]
    for ref in ['Villar','OANet']:
        stats=metrics(g,'fusion')
        base=metrics(g,ref)
        diff=np.concatenate(b['fusion'])-np.concatenate(b[ref])
        for i,metric in enumerate(['brier','ap','hits','log_loss']):
            sign=-1 if metric in ['brier','log_loss'] else 1
            dist=diff[:,i]*sign
            point=sign*(stats[metric]-base[metric])
            lo,hi=np.nanquantile(dist,[.025,.975])
            row=dict(survey=survey,reference=ref,metric=metric,gain=point,lo=lo,hi=hi,
                p=(1+(abs(dist-point)>=abs(point)-1e-14).sum())/(1+np.isfinite(dist).sum()))
            if metric=='brier':
                delta=(pred[ref]-y)**2-(pred['fusion']-y)**2
                total=cw@np.bincount(cluster,weights=delta)
                row['cluster_lo'],row['cluster_hi']=np.quantile(total/(cw@np.bincount(cluster)),[.025,.975])
                row['months']=len(np.unique(cluster))
                influence.append(pd.DataFrame(dict(parent=g.parent,survey=survey,reference=ref,contribution=delta/len(y),
                        leave_one_out=(delta.sum()-delta)/(len(y)-1))))
            out.append(row)
    return out,influence

def compare(raw,windows):
    summary=[];strata=[];cal=[];bins=[];seeds=[];abstain=[];rob=[];influence=[];bias=[];seasons=[]
    register=pd.read_csv('audit/spectral_reconciliation/object_evidence.csv').set_index('parent')
    for (design,origin,s),d in raw.groupby(['design','origin','survey']):
        key=dict(design=design,survey=s,origin=origin)
        for arm in arms:
            summary.append(dict(**key,**metrics(d,arm)))
            for yr,g in d.groupby('year'):
                seasons.append(dict(**key,year=yr,**metrics(g,arm)))
        if design=='development':
            u,w=paired(d,s)
            rob.extend(u);influence.extend(w)
        for m in main_arms:
            for seed in SEEDS:
                seeds.append(dict(**key,seed=seed,arm=m,**metrics(d,m+'_'+str(seed))))
        for name,mask in dict(all=d.n>0,full_fit=~d.failed,failed=d.failed,sparse=d.n<14,very_sparse=d.n<4,
            dense=d.n>=30,medium=(d.n>=14)&(d.n<30),unpaired=d.obs_pairs==0,short=d.obs_span<14,
            uncertain=d.quality>=.12,paired=d.obs_pairs>0,prior_exposure=d.exposed==1,unexposed=d.exposed==0).items():
            g=d[mask]
            if not len(g):continue
            for arm in main_arms+['physical','observing','platt','temperature','isotonic','fit_cal','density_cal']:
                result=metrics(g,arm)
                # Counts for subgroups use selections from the entire annual list.
                chosen=d.groupby('year')[arm].rank(ascending=False,method='max')<=10
                strata.append(dict(**key,stratum=name,**{k:result[k] for k in ['n','positive','brier','log_loss','ap','model','ece','intercept','slope','mean','rate']},
                      full_queue_hits=int(d.loc[chosen&mask,'y'].sum()),full_queue_selected=int((chosen&mask).sum())))
        for arm in main_arms+['platt','isotonic','temperature','fit_cal','density_cal']:
            for b,g in d.groupby(np.minimum((d[arm]*10).astype(int),9)):
                bins.append(dict(**key,model=arm,bin=b,n=len(g),p=g[arm].mean(),observed=g.y.mean()))
        for tag,eligible in {'none':d.n>=0,'support':(d.n>=4)&(d.uncertainty<=.1),
                          'paired14':(d.n>=14)&(d.obs_pairs>0)}.items():
            abstain.append(dict(**key,policy=tag,**metrics(d,'fusion',eligible)))
        strata_key=pd.DataFrame(dict(brightness=pd.qcut(d.level_max,3,labels=False,duplicates='drop'),
           sparse_flag=d.n<14,paired=d.obs_pairs>0,registry=d.exposed,
           targeted=d.parent.isin(register.index),spectral=d.parent.map(register.historical_additional).eq(True)),index=d.index)
        for factors,g in d.groupby([strata_key[c] for c in strata_key]):
            bias.append(dict(**key,**dict(zip(strata_key,factors)),n=len(g),positive=g.y.sum(),
                mean=g.fusion.mean(),brier=((g.fusion-g.y)**2).mean(),old=((g.OANet-g.y)**2).mean()))
    tests=pd.DataFrame(rob)
    confirm=tests.metric.isin(['hits','brier'])
    assert confirm.sum()==8
    tests.loc[confirm,'holm']=multipletests(tests.loc[confirm,'p'],method='holm')[1]
    tables=dict(metrics=summary,coverage=strata,reliability=bins,seeds=seeds,abstention=abstain,opportunity=bias,annual=seasons)
    for name,rows in tables.items():save(pd.DataFrame(rows),M/(name+'.csv'))
    save(tests,V/'paired.csv')
    save(pd.concat(influence),V/'influence.csv')
    print(tests.to_string(index=False),flush=True)
    return pd.DataFrame(summary),pd.DataFrame(strata),pd.DataFrame(seeds),pd.DataFrame(seasons),tests

def perturb(d):
    rows=[]
    d=d.copy()
    d['design']=np.where(d.survey!=d.origin,'transfer',np.where(d.year>=2021,'exposed','development'))
    for (design,origin,s),g in d.groupby(['design','origin','survey']):
        for arm in ['fusion','OANet']:
            q=g.pivot(index='parent',columns='mode',values=arm)
            info=g[g['mode']=='base'].set_index('parent').loc[q.index]
            picked=q.groupby(info.year).rank(method='max',ascending=False)<=10
            for mode in q:
                v=info.assign(**{arm:q[mode]})
                retained=picked.base&picked[mode]
                row=dict(design=design,origin=origin,survey=s,mode=mode,**metrics(v,arm),
                    survived=retained.sum(),retained_hits=info.loc[retained,'y'].sum(),
                    lost_hits=info.loc[picked.base&~picked[mode],'y'].sum(),mean_shift=abs(q[mode]-q.base).mean(),
                    jaccard=retained.sum()/max(1,(picked[mode]|picked.base).sum()))
                rows.append(row)
    frame=pd.DataFrame(rows)
    save(frame,M/'observation_tests.csv')
    return frame

def gates(summary,strata,seeds,annual,tests,stress):
    rows=[]
    for s in ['ATLAS','ZTF']:
        table=lambda df:df[(df.survey==s)&(df.design=='development')]
        d=table(summary).set_index('model')
        sparse=table(strata).query("stratum=='sparse'").set_index('model')
        p=tests[(tests.survey==s)&tests.metric.isin(['brier','hits'])]
        row=dict(survey=s,adjusted=bool((p.holm<.05).all()&(p.lo>0).all()),
              brier_minimum=bool((p[p.metric=='brier'].gain>=.001).all()),
              yield_positive=bool((p[p.metric=='hits'].gain>0).all()),
              ap=bool(d.loc['fusion','ap']>=d.loc[['Villar','OANet'],'ap'].max()),
              calibration=bool(d.loc['fusion','ece']<=d.loc['OANet','ece']+.005),
              sparse=bool(sparse.loc['fusion','brier']<=sparse.loc['OANet','brier']+.005))
        byyear=table(annual).pivot(index='year',columns='model',values='brier')
        transfer=annual[(annual.design=='transfer')&(annual.origin==s)].pivot(index='year',columns='model',values='brier')
        byseed=table(seeds).pivot(index='seed',columns='arm',values='brier')
        stability=table(stress).query("mode in ['red_only','thin','blackout','day30','depth']").groupby('model').survived.mean()
        row.update(years=bool((byyear.fusion-byyear.OANet<=.005).all()),transfer=bool((transfer.fusion-transfer.OANet<=.005).all()),
            seeds=bool((byseed.fusion<byseed.OANet).sum()>=4),stability=bool(stability.fusion>=stability.OANet))
        row['pass_performance']=all(v for k,v in row.items() if k!='survey')
        rows.append(row)
    save(pd.DataFrame(rows),V/'gates.csv')
def main():
    d=pd.read_csv(M/'predictions.csv')
    w=pd.read_csv(M/'windows.csv')
    assert not d.duplicated(['origin','parent']).any()
    assert not w.duplicated(['origin','parent','mode']).any()
    stats=compare(d,w)
    gates(*stats,perturb(w))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
