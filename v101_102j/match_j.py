"""Descriptive matched triplets only. Hindsight covariates never leave these diagnostics."""
from base_j import *
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
def run():
    lock();h,y,sp,ref=load();z=csv('redshift').set_index('oid').loc[h.index]
    c=csv('colors');u=np.load(D/'pred.npz');p=h[sp];t=y[sp]
    matched=[];res=[];summary=[];balance=[];rng=np.random.default_rng(100)
    for group,arm,index in [('H','H',p.index),('pair','pair',p.index),('well','dense',h.index[~sp])]:
        a=c[c.arm==arm].set_index('oid').loc[index].join(z[['z','matched']]).join(h[['parent','truth','subtype','spec_obs']])
        a['position']=a.phase.fillna(-a.tpeak)
        a['count']=np.log1p(a.n);a['extent']=np.log1p(a.span)
        a['strong']=a.dc.abs()>=2*a.err_dc
        if group!='well':
            a['decision']=np.array(['Ia','II','Ibc','missing'])[u[arm+'__base'][:,3].astype(int)]
            a['score']=u[arm+'__base'][:,2]
            a['new']=u[arm+'__B'][:,3]
            a['pIa']=u[arm+'__base'][:,0];a['pII']=u[arm+'__base'][:,1]
            table(a[a.truth=='Ibc'].reset_index(),'outcomes_'+arm)
            slices=[('Ibc_as_'+k,b) for k,b in a[a.truth=='Ibc'].groupby('decision')]
        else:slices=[]
        for k,b in list(a.groupby('truth'))+slices:
            summary.append(dict(group=group,stratum=k,n=len(b),initial=b.c0.count(),repeat=b.dc.count(),exact=b.exact.sum(),strong=b.strong.sum(),strong_exact=(b.strong&b.exact).sum(),**{j:b[j].dropna().median() if b[j].notna().any() else np.nan for j in ['c0','e0','dc','err_dc','tpeak','phase_sd','brightness','z','span','snr','dust']+(['score','pIa','pII'] if group!='well' else [])}))
        # Screen exact spectroscopic labels. Do not pool Ic-BL, IIb or ambiguous subtypes.
        a=a[a.z.notna()&a.matched&a.spec_obs.notna()&a.subtype.isin(['SN Ib','SN Ic','SN Ia','SN II'])]
        for tag,ok in [('initial',a.c0.notna()),('rates',a.dc.notna()),('exact',a.exact)]:
            b=a[ok];case=b[b.truth=='Ibc'];g={}
            if not len(case):continue
            widths=dict(z=.025,brightness=1.0,position=9.,dust=.08,count=.5,extent=.85)
            cols=list(widths);tol=np.array(list(widths.values()))
            for name in ['Ia','II']:
                z0=b[b.truth==name]
                dx=(case[cols].to_numpy()[:,None]-z0[cols].to_numpy()[None])/tol
                cost=(dx**2).sum(2);cost[(np.abs(dx)>1).any(axis=2)]=1.e6
                ii,jj=linear_sum_assignment(cost)
                g[name]={case.index[i]:z0.index[j] for i,j in zip(ii,jj) if cost[i,j]<1.e6}
            ix=[o for o in case.index if all(o in g[k] for k in g)]
            balance.append(dict(group=group,tag=tag,cases=len(case),matched=len(ix),Ia=len(g['Ia']),II=len(g['II'])))
            for o in ix:matched.append(dict(group=group,tag=tag,Ibc=o,Ia=g['Ia'][o],II=g['II'][o]))
            for name in g:
                j=[g[name][o] for o in ix]
                assert len(set(j))==len(j)
                for col in cols+['c0','dc','dg','dr','err_dc','phase_sd']:
                    x=a.loc[ix,col].to_numpy();q=a.loc[j,col].to_numpy();use=np.isfinite(x+q)
                    if not use.any():continue
                    diff=(x-q)[use];sample=rng.choice(diff,(2000,len(diff)))
                    lo,hi=np.quantile(np.median(sample,axis=1),[.025,.975]) if len(diff)>=5 else (np.nan,np.nan)
                    res.append(dict(group=group,tag=tag,reference=name,col=col,n=len(diff),Ibc=np.median(x[use]),control=np.median(q[use]),delta=np.median(diff),lo=lo,hi=hi,maxdiff=np.max(abs(diff))))
    table(matched,'matched');table(res,'contrasts')
    print(table(balance,'balance'));print(table(summary,'diagnosis')[['group','stratum','n','initial','repeat','strong','exact','strong_exact','c0','dc','err_dc']].round(3).to_string(index=False))
    # Equal support conditional discrimination. Restrict comparisons to events with both scores.
    raw=np.load(D/'experts.npz');logs=[]
    for arm in ['H','pair','mono']:
        for name,mask in [('all',np.ones(len(t),bool)),('rate',c[c.arm==arm].set_index('oid').loc[p.index].dc.notna().to_numpy()),('exact',c[c.arm==arm].set_index('oid').loc[p.index].exact.to_numpy())]:
            for mode in ['A','coverage','initial','rates','B','uncertainty']:
                for k in [0,1]:
                    ix=mask&((t==2)|(t==k));s=raw[arm+'__'+mode][ix,k]
                    if sum(t[ix]==2)>1:logs.append(dict(arm=arm,pop=name,mode=mode,k=k,n=sum(ix),Ibc=sum(t[ix]==2),auc=roc_auc_score(t[ix]==2,s)))
    table(logs,'standalone')
    ext=csv('fitted');diagnostics=[]
    for (m,k),a in ext.groupby(['mode','y']):
        diagnostics.append(dict(mode=m,y=k,n=len(a),failed=sum(~a.success),gt1=(a.fni>1).mean(),frac_err=(a.fni_err/a.fni).median(),velocity_err=(a.vej_err/a.vej).median(),rho_mej_velocity=spearmanr(a.mej,a.vej).statistic,overlap=sum(a.oid.isin(h.index))))
    table(diagnostics,'fit_quality')
    a=csv('grid');a=a[a.arm=='H'].set_index('oid');b=csv('grid_repeat').set_index('oid')
    rows=[]
    for j in ['lfni','lv','lm','ld']:
        delta=(a.loc[b.index,j]-b[j]).abs()
        rows.append(dict(parameter=j,n=len(delta),med=delta.median(),q90=delta.quantile(.9),posterior_sd=a.loc[p.index,'sd_'+j].median()))
    table(rows,'grid_stability')
if __name__=='__main__':run()
