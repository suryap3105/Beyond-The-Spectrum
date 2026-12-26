"""Replay withheld-year predictions, alternate input availability and deterministic thinning."""
import json
from early_predict import EarlyCandidate,make_aux,apply,load,check_aux
from early_physics import inputs
from early_decisions import inputs as decisions
from early_sources import ROOT,cohort,DEST,CACHE,BASE,np,pd,joblib,sphere,cKDTree
from precision_metrics import decision,cost_ratio
from precision_robust import make_data
from precision_data import thin
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
from uncertainty import paired

def test_data():
    p=pd.read_csv(ROOT/'objects.csv',index_col='parent')
    d=p[p.status=='later']
    tr=p[p.status=='train']
    assert p.index.is_unique and tr.start.max()+90<d.start.min()
    sub=tr[tr.label.eq('SN IIb')|tr.family.eq('Ibc')]
    assert sub.label.eq('SN IIb').sum()==30 and sub.family.eq('Ibc').sum()==162
    dist=cKDTree(sphere(d.ra,d.dec)).query(sphere(sub.ra,sub.dec))[0]*206264.806
    print('Nearest later parent in arcsec',dist.min(),flush=True)
    assert dist.min()>10
    assert np.isfinite(p.start).all()
    for bad,limit in [([[1,0,10,2]],True),([[-5,1,2,2]],True),([[22,0,-1,1]],False)]:
        try:check_aux(bad,limit)
        except ValueError:continue
        raise AssertionError('Invalid auxiliary input accepted')
    assert check_aux([[-5,1,-1,1]])[0,2]<0

def stress():
    test_data()
    d,b,_,_,_=decisions()
    p,c,u,f=inputs()
    p=p.loc[d.index]
    host=pd.read_parquet(ROOT/'host.parquet').loc[d.index]
    expected=pd.read_csv(ROOT/'results.csv',index_col='parent',float_precision='round_trip').loc[d.index]
    # Include every changed call and representative sparse, missing and complete cases.
    ids=list(d.index[(expected.automatic!=b.new_call)|(expected.confirmed_expansion!=b.expanded_queue)|
                     (expected.expanded_both!=expected.confirmed_expansion)|
                     (expected.screened_queue!=b.expanded_queue)|(expected.screened_recovery!=expected.screened_queue)|
                     (expected.automatic_screened!=b.new_call)|(expected.automatic_screened_recovery!=b.new_call)|
                     (expected.panel_queue!=b.expanded_queue)|(expected.panel_union!=expected.panel_queue)|
                     (expected.automatic_panel!=b.new_call)|(expected.automatic_panel_recovery!=b.new_call)])
    ids+=list(p.index[p.catalog.isna()][:1])+list(p.index[p.z.isna()&p.catalog.notna()][:1])+list(p.index[p.n<14][:2])
    ids+=list(p.index[p.index.isin(f)][:2])
    ids=list(dict.fromkeys(ids))
    model=EarlyCandidate()
    print('Raw holdout replay',len(ids),flush=True)
    for keys in [ids,[ids[0]],[ids[-1]]]:
        q=model.predict({k:c[k] for k in keys},p.loc[keys,['ext0','ext1','z','catalog']],u,f,host.loc[keys],d.old_cut.loc[keys])
        for name in q:
            np.testing.assert_allclose(q[name],expected.loc[keys,name],rtol=1.e-8,atol=1.e-10,err_msg=name)
    print('Raw replay passed',flush=True)
    refit=pd.read_parquet(DEST/'refined_base.parquet')
    scores=[]
    for name in ['base','original_input','thin']:
        info=p.copy()
        if name!='original_input':info['z']=info.catalog
        days='thin' if name=='thin' else 'base'
        x,t,sed=make_data(info,days,name!='original_input')
        stage=pd.read_csv(DEST/f'confirmed_{name}.csv',index_col='parent',float_precision='round_trip').loc[d.index]
        views=pd.read_parquet(DEST/f'calls_{name}.parquet').loc[d.index]
        cover=10*np.sqrt(views.screen.ratio.values*views.fixed.ratio.values)
        if name=='base':
            aux={k:pd.read_parquet(ROOT/f'early_{k}.parquet').loc[d.index] for k in ['fixed','free']}
            gain=b.cool_gain.values
        elif name=='original_input':
            aux={k:pd.read_parquet(ROOT/f'early_{k}.parquet').loc[d.index] for k in ['fixed','free']}
            missing=info.z.isna()
            aux['fixed'].loc[missing]=aux['free'].loc[missing]
            gain=np.where(missing,refit.loc[d.index].free_cool_gain,b.cool_gain)
        else:
            # All automatic admissions and rescues require a previous score above 0.5.
            # Skip expensive physical refits for rows that cannot enter either path.
            idx=d.index[(stage.score>.5)|d.old_cut]
            print('Thin replay candidates',len(idx),flush=True)
            photos={k:thin(c[k],k) for k in idx}
            obs,gain0=make_aux(idx,info,photos,u,f)
            aux={k:v.reindex(d.index,fill_value=0.) for k,v in obs.items()}
            gain=pd.Series(gain0,index=idx).reindex(d.index,fill_value=0.).values
        result=apply(x,t,sed,aux,host,gain,stage.score.values,cover,views.free.ratio.values,d.old_cut.values)
        if name=='base':
            for key in result:
                np.testing.assert_allclose(result[key],expected[key],rtol=1e-8,atol=1e-10,err_msg=key)
        result.to_csv(ROOT/f'replay_{name}.csv')
        for key,keep in [('previous',stage.score>1),('automatic',result.automatic),
                         ('recovery',result.automatic_recovery),('automatic_screened',result.automatic_screened),
                         ('automatic_screened_recovery',result.automatic_screened_recovery),
                         ('frozen_queue_screened',result.screened_queue),
                         ('frozen_queue_recovery',result.screened_recovery),
                         ('automatic_panel',result.automatic_panel),('automatic_panel_recovery',result.automatic_panel_recovery),
                         ('frozen_panel_queue',result.panel_queue),('frozen_panel_recovery',result.panel_recovery),
                         ('frozen_panel_union',result.panel_union)]:
            scores.append(dict(panel=name,arm=key,**decision(d,keep)))
        print(name,[(row['arm'],row['tp'],row['fp']) for row in scores[-5:]],flush=True)
    pd.DataFrame(scores).to_csv(ROOT/'stress.csv',index=False)
    paired_data=d.copy()
    for mode in ['fixed','free']:
        paired_data[mode]=pd.read_parquet(ROOT/f'families_{mode}.parquet').loc[d.index].both.Ibc
    pd.DataFrame(paired(paired_data,d.year.values,'both','free',['fixed'])).to_csv(ROOT/'paired.csv',index=False)
    (ROOT/'verified.json').write_text(json.dumps(dict(later=len(d),raw_replay=len(ids),
           matched=bool(expected.loc[d.preserve,'panel_queue'].all()),
           prior_queue_retained=int(d.y@(b.expanded_queue&expected.panel_queue)),
           confirmed_retained=int(d.y@(b.new_call&expected.automatic_panel)),training_iib=30,training_ibc=162),indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        stress()
