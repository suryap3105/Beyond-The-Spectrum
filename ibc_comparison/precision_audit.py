"""Summarize matched fit tests, the original two policies, and difficult-event strata."""
from precision_metrics import *
from sklearn.metrics import average_precision_score

def fitting():
    results=[]
    for tag in ['','refined_']:
        d=pd.read_csv(DEST/(tag+'parameters.csv.gz'),low_memory=False)
        assert d[['parent','source','model','parameter','zmode']].duplicated().sum()==0
        assert np.isfinite(d[['q16','q50','q84','value','prior_delta','start_delta']].values).all()
        assert ((d.q16<=d.q50)&(d.q50<=d.q84)).all()
        sim=d[d.source=='sim']
        real=d[d.source=='data']
        assert sim.parent.nunique()==512 and real.parent.nunique()==96
        for mode in ['fixed','free']:
            for model in d.model.unique():
                q=sim[(sim.model==model)&(sim.zmode==mode)]
                t=real[(real.model==model)&(real.zmode==mode)]
                for v,g in q.groupby('parameter'):
                    u=t[t.parameter==v]
                    assert len(u)==96 and len(g)==128
                    results.append(dict(fit='refined' if tag else 'original',mode=mode,model=model,variable=v,unit=g.units.iloc[0],
                        bias=g.error.median(),MedAE=g.abs_error.median(),p90=g.abs_error.quantile(.9),
                        synthetic_noise=g.noise_width.median(),one_width=g.within_noise.mean(),
                        real_noise=u.noise_width.median(),real_start=u.start_delta.median(),real_prior=u.prior_delta.median(),
                        pinned=u.pinned.mean(),real_improved10=u.best_gain.gt(.10).mean(),real_shift=u.prior_rms.median(),
                        real_init=u.init_rms.median(),net_rms=g.signal_rms.median(),favored=g.preferred.eq(model).mean(),
                        sparse_recovery=g.loc[g['sparse'],'preferred'].eq(model).mean(),dense_recovery=g.loc[~g['sparse'],'preferred'].eq(model).mean()))
    summary=pd.DataFrame(results)
    summary.to_csv(DEST/'validation.csv',index=False)
    print(summary.query("variable=='epoch'")[['fit','mode','model','real_improved10','pinned','real_init','real_shift','net_rms','sparse_recovery','dense_recovery']].round(4).to_string(index=False))
    print(summary.query("fit=='refined' and mode=='fixed'")[['model','variable','unit','MedAE','p90','real_noise','real_prior','real_start','one_width']].round(4).to_string(index=False))

def original():
    d=baseline()
    d['error']=np.select([d.old_cut&d.y.eq(0),d.preserve,d.y.eq(1)],['false','true','missed'],default='negative')
    d['sparse90']=d.n.lt(14)
    d['supplement']=cohort().catalog.notna()&~d.has_z
    d[['year','n','label','has_z','supplement','old_cost','old_cut','preserve','error','final']].to_csv(DEST/'baseline.csv')
    print(d[d.error.ne('negative')].groupby(['error','label'])[['old_cost','sparse90','supplement']].agg({'old_cost':['size','sum'],'sparse90':'sum','supplement':'sum'}).to_string())

if __name__=='__main__':
    original()
    fitting()
