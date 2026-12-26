"""Correlations, missingness and held-out permutation within source and support."""
from common import *
from scipy.stats import spearmanr,false_discovery_control
import warnings,ast
warnings.filterwarnings('ignore',message='Skipping features without any observed values')
def names():
    tail=next(a for a in ast.walk(ast.parse((G.parent/'tree_path.py').read_text())) if isinstance(a,ast.Assign) and getattr(a.targets[0],'id','')=='keys')
    end=tail.value.func.value.value.split()
    day=[str(i) for i in [-15,-10,-5,0,5,10,15,20,30,45,60]]
    band='log_peak absolute_peak rise_half fall_half FWHM rise_lower_bound fall_lower_bound pre_peak_span post_peak_span late_slope plateau_slope pre_peak_slope'.split()+['relative_'+d for d in day]
    v=[b+'_'+n for b in 'gr' for n in band]+['g_minus_r_peak_epoch']+['g_minus_r_'+d for d in day]+['colour_slope_0_15','colour_slope_15_30']+end
    assert len(v)==len(set(v))==121 and v[94]=='first_gr' and v[76]=='color'
    return v
def correlation(x,y,h):
    ns=names();rows=[]
    frame=pd.DataFrame(x,columns=ns)
    frame.corr(method='spearman',min_periods=100).to_csv(G/'feature_matrix.csv')
    for task,i,j in [('Ia',0,-1),('II',1,-1),('Ibc',2,-1),('Ibc_vs_Ia',2,0),('Ibc_vs_II',2,1)]:
        use=(y==i)|(y==j)|(j<0);z=y==i
        for k,key in enumerate(ns):
            raw=x[:,k];a=np.isfinite(raw)
            for kind,vec,valid in [('value',raw,use&a),('observed',a.astype(int),use)]:
                n=valid.sum();pos=sum(z&valid);rho=p=np.nan
                if min(pos,n-pos)>=10 and np.ptp(vec[valid])>0:
                    rho,p=spearmanr(vec[valid],z[valid])
                def subgroup(source):
                    mask=valid&(h.source.values==source);u=z[mask]
                    if min(sum(u),sum(~u))>=5 and np.ptp(vec[mask])>0:return spearmanr(vec[mask],u).statistic
                    return np.nan
                rows.append(dict(task=task,feature=key,index=k,kind=kind,group=next(g for g,c in groups.items() if k in c),valid=n,positive=pos,rho=rho,p=p,BTS=subgroup('BTSbot'),ALeRCE=subgroup('ALeRCE')))
    df=pd.DataFrame(rows);ok=df.p.notna()
    df.loc[ok,'q_BH']=false_discovery_control(df.loc[ok,'p'].values)
    df['absrho']=df.rho.abs()
    df=df.sort_values(['task','kind','absrho'],ascending=[True,True,False])
    table(df,'correlations')
    print(df.query("task=='Ibc_vs_Ia' and kind=='value'").head(6).round(4).to_string(index=False),flush=True)
def run():
    h,y,x,q,s=data();correlation(x,y,h)
    blocks={**groups,'all_color':colors,'support_uncertainty':groups['support']+groups['fit_uncertainty']}
    rng=np.random.default_rng(121712);nrep=20
    ref=np.load(G.parent/'control_scores.npz')
    baseline={'ET':ref['trees121'][ref['ok']],'frozen':q[:,:3]}
    preds={name:np.zeros((len(blocks),nrep,len(y),3)) for name in baseline}
    for k,tr,ca,th,te in rotations(h):
        forest_k=forest(k).fit(x[tr],y[tr]);pred,md=frozen(x,k)
        z=x[te];np.testing.assert_allclose(forest_k.predict_proba(z),baseline['ET'][te])
        np.testing.assert_allclose(pred(z),baseline['frozen'][te],atol=1e-8)
        levels=h.source.to_numpy()[te]+'_'+np.where(s['repeat'].values[te],'repeat',np.where(s.paired.values[te],'single','none')).astype(object)
        part=[np.flatnonzero(levels==b) for b in np.unique(levels)]
        seq=np.tile(np.arange(len(te)),(nrep,1))
        for r in seq:
            for j in part:r[j]=rng.permutation(j)
        for g,(key,ix) in enumerate(blocks.items()):
            w=np.tile(z,(nrep,1,1));w[:,:,ix]=z[seq][:,:,ix];w=w.reshape(-1,x.shape[1])
            for name,func in [('ET',forest_k.predict_proba),('frozen',pred)]:
                preds[name][g][:,te,:]=func(w).reshape(nrep,len(te),3)
        print('permuted',k,flush=True)
    rows=[]
    for key,a in preds.items():
        ref=report_metrics(y,baseline[key])
        for g,block in enumerate(blocks):
            for j in range(nrep):
                scores=report_metrics(y,a[g,j])
                rows.append(dict(model=key,group=block,draw=j,**{m:ref[m]-scores[m] for m in scores}))
    df=table(rows,'permutation_draws')
    table(df.groupby(['model','group'],as_index=False).mean().drop(columns='draw'),'permutation')
if __name__=='__main__':run()
