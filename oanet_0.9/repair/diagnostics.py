"""Descriptive checks. Frozen comparison family is unchanged."""
from repair.common import *
from repair.statistics import metrics,arms
from evaluate import counts,yield_batch,ap_batch
from itertools import combinations
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from repair.spectra import S

def main():
    d=pd.read_csv(M/'predictions.csv')
    rows=[];ci=[];seed=[];pairs=[];changes=[]
    for (design,s),g in d.groupby(['design','survey']):
        for yr in g.year.unique():
            for arm in arms:
                rows.append(dict(design=design,survey=s,omitted=yr,**metrics(g[g.year!=yr],arm)))
        for arm in ['fusion','OANet','Villar']:
            sel=g.groupby('year')[[f'{arm}_{k}' for k in SEEDS]].rank(ascending=False,method='max')<=10
            for a,b in combinations(sel,2):
                overlap=(sel[a]&sel[b]).sum()
                seed.append(dict(design=design,survey=s,model=arm,seed_a=a,seed_b=b,overlap=overlap,
                             jaccard=overlap/max(1,(sel[a]|sel[b]).sum())))
        if design!='development':continue
        rng=np.random.default_rng(901)
        years=g.year.to_numpy()
        y=g.y.to_numpy()
        # All alternative arms are exploratory, conditional on these forecasts.
        for a in arms:
            if a=='OANet':continue
            diff=(g.OANet.values-y)**2-(g[a].values-y)**2
            rng=np.random.default_rng(901)
            sample=np.concatenate([counts(rng,years,100)@diff/len(y) for _ in range(40)])
            ci.append(dict(survey=s,arm=a,reference='OANet',brier_reduction=diff.mean(),
                     lo=np.quantile(sample,.025),hi=np.quantile(sample,.975)))
    save(pd.DataFrame(rows),V/'season_omissions.csv')
    save(pd.DataFrame(seed),V/'seed_overlap.csv')
    save(pd.DataFrame(ci),V/'exploratory_brier.csv')
    # Same target parents, same year and survey, pair local and transferred predictions.
    local=d[d.design=='development'].set_index('parent')
    remote=d[d.design=='transfer'].set_index('parent').loc[local.index]
    assert (remote.y==local.y).all()
    for s,g in local.groupby('survey'):
        for arm in ['fusion','OANet','Villar','physical','observing']:
            x=remote.loc[g.index,arm]
            delta=(x-g.y)**2-(g[arm]-g.y)**2
            rng=np.random.default_rng(901)
            boot=np.concatenate([counts(rng,g.year.values,100)@delta.values/len(g) for _ in range(40)])
            pairs.append(dict(target=s,model=arm,n=len(g),local_reduction=delta.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    save(pd.DataFrame(pairs),V/'matched_transfer.csv')
    audited=pd.read_csv(S/'object_evidence.csv')
    disputed=audited.loc[audited.unresolved_conflict,'parent']
    for s,g in d[d.design=='exposed'].groupby('survey'):
        choose=g.parent.isin(disputed)
        for arm in ['OANet','fusion']:
            delta=lambda y:(g.Villar-y)**2-(g[arm]-y)**2
            orig=delta(g.y)
            flip=delta(1-g.y)
            changes.append(dict(survey=s,model=arm,flagged=choose.sum(),original=orig.mean(),
                exclude=orig[~choose].mean(),adverse=np.where(choose,np.minimum(orig,flip),orig).mean(),
                favourable=np.where(choose,np.maximum(orig,flip),orig).mean()))
    save(pd.DataFrame(changes),V/'fixed_label_bounds.csv')
    b=pd.read_csv(M/'reliability.csv').query("design=='development'")
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for s,ax in zip(['ATLAS','ZTF'],axes):
        ax.plot([0,1],[0,1],'--',lw=1,c='#7d8c91')
        for model,c in [('OANet','#355279'),('fusion','#007968'),('isotonic','#ac512b')]:
            q=b[(b.survey==s)&(b.model==model)]
            ax.plot(q.p,q.observed,label=model,c=c,lw=1.4)
            ax.scatter(q.p,q.observed,s=9+4*np.sqrt(q.n),alpha=.8,c=c)
        ax.set(title=s,xlim=(-.025,1.025),ylim=(-.025,1.025),xlabel='Mean forecast',ylabel='Catalogue Ibc fraction')
        ax.legend(frameon=False)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('2019–20 development folds  /  Larger points indicate more parents')
    fig.savefig(M/'reliability.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
