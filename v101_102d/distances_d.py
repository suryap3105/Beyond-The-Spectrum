"""Export inferred distances only when the geometric and measurement quality gates pass."""
from blocks import *
from hosts import mjd
from physical import Planck13
def table():
    z=pd.read_csv(R/'hosts.csv',index_col=0,dtype={'galaxy':str,'second_galaxy':str},float_precision='round_trip')
    a=pd.read_csv(R/'acquisition.csv',index_col=0,float_precision='round_trip')
    assert a.index.equals(z.index)
    out=z[['cohort','galaxy','source','sep','offset_norm','assoc_weight','rival_weight','null_weight',
           'second_galaxy','accepted','match_time_utc','association_receipt_mjd','live_eligible']].copy()
    out['release_bound']=mjd('2017-09-20')
    out['original_trigger_mjd']=a.trigger
    out['quality_pass']=z.distance_available
    out['usable_by_clock']=z.distance_available&(a.trigger>out.release_bound)
    out['reason']=np.select([z.galaxy.isna(),~z.accepted,z.source.eq('conflict'),~z.distance_available,~out.usable_by_clock],
                            ['no_candidate','geometry','disagreement','no_secure_measurement','no_trigger'],default='research')
    for name,v,e in [('priority',z.z,z.ze),('photo',z.photo_z,z.photo_e),('spec',z.spec_z,z.spec_e)]:
        v=v.where(z.accepted);e=e.where(z.accepted)
        assert v.isna().equals(e.isna())
        out[name+'_z']=v
        out[name+'_sigma_z']=e
        for label,value in [('central',v),('lo',(v-e).clip(lower=.0001)),('hi',v+e)]:
            dm=distances(value.values)[0]
            out[name+'_'+label+'_Mpc']=10**((dm-25)/5)
            if label=='central':
                out[name+'_modulus']=dm
                j=v.notna()
                assert np.allclose(out.loc[j,name+'_central_Mpc'],Planck13.luminosity_distance(v[j].values).value)
        low=out[name+'_lo_Mpc'];high=out[name+'_hi_Mpc'];d=out[name+'_central_Mpc']
        assert ((low<d)&(high>d)|v.isna()).all()
    assert out.priority_z.notna().equals(z.distance_available)
    assert not out.live_eligible.any()
    return out
if __name__=='__main__':
    t=table()
    t.to_csv(R/'distance_estimates.csv')
    print(t.groupby('cohort')[['quality_pass','usable_by_clock','live_eligible']].sum())
    print(t.groupby('cohort').priority_central_Mpc.describe().round(2))
