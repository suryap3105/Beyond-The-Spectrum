"""Development audit, identity checks, raw input replay and independent evidence removal."""
from auto_dev import *
from auto_infer import Day90
from early_physics import inputs as old_inputs
from extend_automatic import automatic_input
from auto_policy import finish,favour_plateau
import json

def dev():
    d=baseline()
    p,c,f=data()
    p=p.loc[d.index]
    _,_,limits,prior_flux=old_inputs()
    host=pd.read_parquet(OUT.parent/'early/host.parquet').loc[d.index]
    results=[]
    api=Day90()
    for panel in ['base','original_input','thin']:
        info=p[['ext0','ext1','z','catalog']].copy()
        if panel=='original_input':info['catalog']=np.nan
        tag='thin' if panel=='thin' else 'base'
        r=inputs(d,panel)
        visits=c if tag=='base' else {k:thin(c[k],k) for k in d.index}
        s,x=cached(p,TAGS,panel,all_tables=True)
        old=automatic_input(r)
        prior=panels(old,s,x)
        need=targets(r,s,x)|(old.panel_queue&prior.queue_wide)
        if panel=='base':
            v=pd.read_parquet(OUT/'stability_dev.parquet').loc[d.index]
            missing=need&v.fixed_II.isna()
            if missing.any():v.update(robust(visits,info,f,list(d.index[missing])))
        else:v=robust(visits,info,f,list(d.index[need]))
        assert v.loc[need].notna().all().all()
        free=bank(d.index,tag=tag)
        z=info.z.fillna(info.catalog)
        q=decisions(r,s,x,v,free,z)
        q['previous']=finish(prior,old,v,x,favour_plateau(free,z)).queue_final
        def raw(ids):
            return api.predict({k:visits[k] for k in ids},info.loc[ids],limits,prior_flux,host.loc[ids],f,compare=True)
        if panel=='thin':
            # Earlier caches omit refits below the old admission floor. Recompute every
            # low-scoring object that can reach the expanded admission path from raw data.
            ids=list(d.index[(r.p>=.15)&(r.prior_score<=.5)])
            print('Thin uncached',len(ids),flush=True)
            if ids:q.loc[ids]=raw(ids).loc[ids,q.columns]
        ref=pd.read_csv(OUT.parent/'extended'/f'no_queue_{panel}.csv',index_col='parent').loc[d.index]
        np.testing.assert_array_equal(q.previous,ref.automatic_full)
        audit=pd.concat([d[['oid','label','family','y','preserve','n','year']],q],axis=1)
        audit.to_csv(OUT/f'development_{panel}.csv')
        for name in ['previous','initial','screened','stable','expanded','conservative','automatic','recovery']:
            flag=q[name]
            for label,mask in [('all',d.y>=0),('sparse',p.n<14),('dense',p.n>=14)]+[(str(int(y)),d.year==y) for y in sorted(d.year.unique())]:
                results.append(dict(panel=panel,group=label,arm=name,**decision(d[mask],flag[mask])))
            print(panel,name,decision(d,flag),flush=True)
        pd.DataFrame(results).to_csv(OUT/'development_metrics.csv',index=False)
        if panel=='base':
            ids=list(d.index[q.previous.ne(q.automatic)|q.conservative.ne(q.automatic)|q.automatic.ne(q.recovery)])
            ids+=list(p.index[p.z.isna()&p.catalog.notna()][:2])+list(p.index[p.catalog.isna()][:1])
            ids+=list(p.index[p.index.isin(f)][:3])+list(p.index[p.n.lt(14)][:3])
            ids=list(dict.fromkeys(ids))
            print('Raw',len(ids),flush=True)
            for keys in (ids,[ids[0]]):
                pred=raw(keys)
                for key in q:
                    np.testing.assert_allclose(pred[key],q.loc[keys,key],rtol=1.e-7,atol=1.e-8,err_msg=key)
            check=dict(replay=len(ids),n=len(q),lost_originals=list(d.index[d.preserve&~q.automatic]),
                       added_true=list(d.index[q.automatic&~q.previous&d.y.eq(1)]),
                       lost_true=list(d.index[~q.automatic&q.previous&d.y.eq(1)]),
                       added_false=list(d.index[q.automatic&~q.previous&d.y.eq(0)]),
                       removed_false=list(d.index[~q.automatic&q.previous&d.y.eq(0)]))
            print(check,flush=True)
            (OUT/'dev_audit.json').write_text(json.dumps(check,indent=2))
    print('All development checks passed',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):dev()

