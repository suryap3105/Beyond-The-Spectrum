"""End-to-end historical replay and research inference for the extended classifier."""
from extend_stability import panels,robust,TAGS,prior_scores
from extend_decisions import *
from extend_features import data,thin
from early_physics import inputs as prior_inputs
from extend_distance import bank,redshift_check
from extend_features import validate,fit_lightcurve
import json

def favour_plateau(free,z):
    dist=redshift_check(free,z)
    return dist.plateau.lt(dist.arn)

def finish(q,r,v,x,distance):
    out=q.copy()
    out['automatic_final']=q.automatic
    if 'panel_queue' in r:
        stable=v.no_ia_II.ge(.75)&x['fixed'].sed_IIb_preference.gt(0)
        accept=~(r.panel_queue&stable)
        out['queue_stable']=q.queue_primary&accept
        # Post-hoc sensitivity analysis, designed after inspecting errors.
        # Require persistent Type II support plus agreement in both tail and fitted z.
        late=x['fixed'].plateau_last.abs()<x['fixed'].arn_last.abs()
        out['tail_warning']=r.panel_queue&q.queue_wide&v.fixed_II.ge(.75)&late&distance
        accept &= ~out.tail_warning
        out['queue_final']=q.queue_primary&accept
        out['queue_more']=q.queue_plus&accept
        out['queue_max']=q.queue_wide&accept
    return out

def check_views(q,r,c,info,f,x,cache_tag=None):
    v=pd.DataFrame(index=r.index,columns=['no_ia_II','fixed_II','no_aug_II'],dtype=float)
    distance=pd.Series(False,index=r.index)
    if 'panel_queue' in r:
        ids=list(r.index[r.panel_queue&q.queue_wide])
        if ids:v=robust(c,info,f,ids)
        z=info.reindex(columns=['z','catalog']).bfill(axis=1).iloc[:,0]
        if cache_tag:
            distance=favour_plateau(bank(r.index,tag=cache_tag),z)
        else:
            for k in ids:
                if pd.isna(z[k]) or v.at[k,'fixed_II']<.75:continue
                params=fit_lightcurve(validate(c[k],90),'ZTF',info.loc[k,['ext0','ext1']].to_numpy(float),np.nan)
                free=pd.DataFrame([params],index=[k]).add_prefix('free_')
                distance[k]=favour_plateau(free,z.loc[[k]]).iloc[0]
    return finish(q,r,v,x,distance)

class FinalCandidate:
    """Use the original trigger and only measurements as of observer day 90."""
    def predict(self,visits,info,limits=None,previous_flux=None,host=None,extended_flux=None,queue=None):
        with threadpool_limits(limits=1):
            flux=(previous_flux or {}) if extended_flux is None else extended_flux
            r,s,x=inference(visits,info,limits or {},previous_flux or {},host,flux,TAGS,queue,all_tables=True)
            q=panels(r,s,x)
            return check_views(q,r,visits,info.loc[r.index],flux,x)

def measure():
    d,r=read()
    p,c,f=data()
    s,x=prior_scores(d.index)
    q=panels(r,s,x)
    v=pd.read_parquet(OUT/'stability.parquet').loc[d.index]
    result=finish(q,r,v,x,favour_plateau(bank(d.index),d.catalog))
    t=summary(d,r,result)
    t.to_csv(OUT/'final_metrics.csv',index=False)
    sample=d[['oid','label','family','species','y','year','n','old_cut','preserve','at36']]
    full=pd.concat([sample,r[['panel_queue','panel_recovery','panel_union','automatic_panel','automatic_panel_recovery']],result],axis=1)
    full.to_csv(OUT/'final.csv')
    full.loc[r.panel_queue&d.y.eq(0)].to_csv(OUT/'final46.csv')
    flags=result.queue_final
    errors=full[flags&d.y.eq(0)].copy()
    obs=pd.read_parquet(OUT/'forced.parquet')
    errors['pre']=errors.index.isin(obs[obs.dt<0].parent)
    errors['any_extra']=errors.index.isin(obs.parent)
    errors.to_csv(OUT/'final_errors.csv')
    assert flags[d.preserve].all()
    print(t[t.group.eq('all')][['arm','tp','fp','retained','original68','automatic68','Ia','IIb','II_other','sparse','fp36','F1']].round(4).to_string(index=False),flush=True)
    print('new',d.loc[flags&~r.panel_queue,'label'].to_dict(),'removed',d.loc[~flags&r.panel_queue,'label'].value_counts().to_dict(),flush=True)
    rows=[]
    for name,rank in [('cost',s['fixed'].cost),('previous',r.auto_score),('pool',np.sqrt(s['fixed'].cost*r.auto_score))]:
        for cap in [20,25]:
            score=rank.where(flags,0.)
            threshold=np.sort(score[d.y.eq(0)])[::-1][cap]
            rows.append(dict(arm=name,cap=cap,**decision(d,score>threshold)))
    pd.DataFrame(rows).to_csv(OUT/'final_caps.csv',index=False)
    return result

def verify(result):
    d,r=read()
    p,c,f=data()
    p=p.loc[d.index]
    _,_,u,early=prior_inputs()
    host=pd.read_parquet(OLD/'host.parquet')
    changed=(r.panel_queue!=result.queue_final)|(r.panel_queue!=result.queue_max)|(r.automatic_panel!=result.automatic_final)
    ids=list(d.index[changed])+list(d.index[d.catalog.isna()][:1])+list(d.index[d.z.isna()&d.catalog.notna()][:1])
    ids+=list(d.index[d.index.isin(f)][:2])+list(d.index[d.n.lt(14)][:2])
    ids=list(dict.fromkeys(ids))
    print('Raw episodes',len(ids),flush=True)
    m=FinalCandidate()
    def raw(ks,queue):
        return m.predict({k:c[k] for k in ks},p.loc[ks,['z','catalog','ext0','ext1']],u,early,host.loc[ks],f,queue)
    for keys in (ids,[ids[0]]):
        actual=raw(keys,d.old_cut.loc[keys])
        for key in result:
            np.testing.assert_allclose(actual[key],result.loc[keys,key],rtol=1.e-7,atol=1.e-8,err_msg=key)
    auto=raw([ids[-1]],None)
    assert not auto.columns.str.startswith('queue').any()
    assert auto.automatic_final.iloc[0]==result.loc[ids[-1],'automatic_final']
    print('Raw replay passed',flush=True)
    rows=[]
    for panel in ['base','original_input','thin']:
        _,old=read(panel)
        scores,features=cached(d,TAGS,panel,all_tables=True)
        part=panels(old,scores,features)
        visits=c if panel!='thin' else {k:thin(c[k],k) for k in d.index}
        info=p.drop(columns=['catalog']) if panel=='original_input' else p
        v=check_views(part,old,visits,info,f,features,'thin' if panel=='thin' else 'base')
        if panel=='base':
            for key in result:np.testing.assert_allclose(v[key],result[key],rtol=1.e-7,atol=1e-8,err_msg=key)
        for key in ['panel_queue','automatic_panel','queue_add','queue_strict','queue_balance','queue_extended',
                    'automatic','automatic_more','automatic_final','queue_stable','queue_final','queue_more','queue_max']:
            flag=v[key] if key in v else old[key]
            rows.append(dict(panel=panel,arm=key,**decision(d,flag)))
        print(panel,rows[-3],flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'final_stress.csv',index=False)
    table[~table.arm.isin(['automatic_final','queue_final','queue_more','queue_max'])].to_csv(OUT/'stress.csv',index=False)
    k=result.queue_final
    audit=dict(raw_replay=len(ids),score_replay=len(d),prior65=int(k@d.preserve.astype(int)),
               prior68=int((k&r.panel_queue)@d.y),tp=int(k@d.y),fp=int(k@(1-d.y)))
    print(audit,flush=True)
    (OUT/'final_verified.json').write_text(json.dumps(audit,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):verify(measure())

