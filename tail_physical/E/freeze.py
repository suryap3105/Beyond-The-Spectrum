"""One pass per approved stage. Reads no event labels."""
from common import *
from fit import margin,RECIPES
from threadpoolctl import threadpool_limits
import joblib

def choose(scores,k):
    x=scores.sort_values(ascending=False,kind='stable')
    if len(x)<=k:return x.index
    if x.iloc[k-1]!=x.iloc[k]:return x.index[:k]
    return x.index[x>x.iloc[k-1]]
def main(stage):
    assert stage in ['cal_scores','outer_scores']
    outer=stage=='outer_scores'
    c,p=require('fit')
    validate('plan')
    if outer:
        validate('calibration')
        thresholds=load(D/'calibration'/'thresholds.json')
    else:
        assert not (D/'calibration').exists()
    a=parents()
    a=a.loc[a.stage.eq('evaluation' if outer else 'calibration')].copy()
    ids=a.index
    assert len(ids)==(2764 if outer else 499) and a.survey.eq('ZTF').all()
    dest=begin(stage)
    path=pinned(W/'locked.parquet',p['sha256_R1']['locked.parquet'])
    cols=['parent','horizon','physical_raw','physical_blind_raw','combined_blind_admit',
          'physical_blind_admit','temporal_admit','n','span','redshift_available']
    history=['combined','combined_blind']
    for arm in history:
        cols.extend([arm,arm+'_admit',arm+'_call',arm+'_raw'])
    lock=pd.read_parquet(path,filters=[('parent','in',list(ids)),('horizon','==',90)],
                         columns=list(dict.fromkeys(cols))).xs(90,level='horizon')
    assert lock.index.is_unique and set(lock.index)==set(ids)
    lock=lock.loc[ids]
    assert lock.combined_blind_admit.eq(lock.physical_blind_admit|lock.temporal_admit).all()
    f=fits(ids)
    common=a[['manifest_row','year','start','pipeline']].copy()
    common['n']=lock.n
    common['sparse']=lock.n<14
    common['has_z']=lock.redshift_available
    common['admit']=lock.combined_blind_admit
    common['temporal_only']=lock.temporal_admit&~lock.physical_blind_admit
    common['free_status']=f.free_status
    common['known_status']=f.known_status
    assert common.n.ge(1).all() and lock.span.le(90.00001).all()
    data={}
    models=pd.read_csv(D/'fit'/'models.csv')
    maps=joblib.load(D/'fit'/'probability_maps.joblib') if outer else {}
    seed_names=[]
    for arm in ['free','known']:
        x,mask=xpart(f,arm)
        base=lock['physical_blind_raw' if arm=='free' else 'physical_raw']
        assert base.notna().eq(mask).all()
        data['P0' if arm=='free' else 'A_P0']=base
        for run in models[models.arm==arm].itertuples():
            if run.seed!=c['seed']:
                if not outer:continue
                seed_names.append(run.name)
            model=joblib.load(D/'fit'/run.file)
            assert model['seed']==run.seed and model['recipe']==run.recipe
            m=pd.Series(np.nan,index=ids)
            m.loc[mask]=margin(model,x.loc[mask])
            data[run.name]=m
            if outer and run.name in RECIPES:
                common.loc[mask,'prob_'+run.name]=maps[run.name].predict_proba(m[mask].values[:,None])[:,1]
    arms=list(data)
    for arm,s in data.items():
        assert s.dropna().gt(c['score_floor']).all()
        common[arm+'_raw']=s
        common[arm]=s.where(common.admit&s.notna(),c['score_floor'])
    for arm in history:
        common[arm]=lock[arm]
        common[arm+'_raw']=lock[arm+'_raw']
        common[arm+'_admit']=lock[arm+'_admit']
        common[arm+'_archived_np']=lock[arm+'_call'].eq('automatic')
        assert common[arm].eq(lock[arm+'_raw'].where(lock[arm+'_admit'],c['score_floor'])).all()
    np_arms=[arm for arm in arms+history if arm not in seed_names]
    assert np.isfinite(common[np_arms].values).all()
    if outer:
        assert set(thresholds)==set(np_arms)
        for arm in np_arms:
            common[arm+'_np']=common[arm]>thresholds[arm]
            if arm in history:assert common[arm+'_np'].eq(common[arm+'_archived_np']).all()
        lists={}
        for arm in arms+history:
            eligible=common[arm]>c['score_floor']
            for k in c['capacity']:
                picks=pd.Series(False,index=ids)
                for yr in [2021,2022,2023]:
                    sub=common.loc[eligible & common.year.eq(yr),arm]
                    take=choose(sub,k)
                    picks.loc[take]=True
                    assert len(take)<=k
                lists[arm+'_K'+str(k)]=picks
        common=pd.concat([common,pd.DataFrame(lists)],axis=1)
    common.to_parquet(dest/'locked.parquet')
    seal(dest,n=len(ids),arms=np_arms,seed_names=seed_names,history=history,admitted=int(common.admit.sum()),
         identity_hash=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),model_receipt=sha(D/'fit'/'receipt.json'))
    print(stage,len(ids),'admitted',int(common.admit.sum()),'arms',np_arms)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(sys.argv[1])
