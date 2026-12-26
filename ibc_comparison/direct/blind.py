"""Reproduce the redshift-blind forecast and recover its historical panel votes."""
from history import HERE,ROOT,pd,np,verify,api,threadpool_limits,patch
import auto_forecast as forecast

def replay():
    verify()
    calculate=api.stages
    votes=[]
    def record(*args):
        r=calculate(*args)
        votes.append(r)
        return r
    with patch.object(api,'stages',record):q=forecast.table(True)
    old=pd.read_csv(ROOT/'automatic/forecast_blind.csv',index_col='parent')
    assert old.index.equals(q.index)
    for name in q:np.testing.assert_allclose(q[name],old[name],rtol=1e-7,atol=1e-8,err_msg=name)
    assert votes[0].index.equals(q.index)
    votes[0].to_csv(HERE/'votes_blind.csv')
    print('blind replay passed',len(q))
if __name__=='__main__':
    with threadpool_limits(limits=1):replay()

