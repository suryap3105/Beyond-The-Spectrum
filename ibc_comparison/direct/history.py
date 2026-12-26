"""Record the older automatic votes without changing any score. Verify against the frozen run."""
from extra import ROOT,HERE,np,pd,json
from unittest.mock import patch
from auto_data import digest,BTS
from auto_forecast import inputs,metadata,fit
import auto_infer as api
from threadpoolctl import threadpool_limits

def verify():
    a=ROOT/'automatic'
    lock=json.loads((a/'forecast.json').read_text())
    assert digest(a/'model.json')==lock['freeze']
    files=json.loads((a/'model.json').read_text())['files']
    assert all(digest(ROOT/k)==sha for k,sha in files.items())
    assert all(digest(a/f'forecast_{tag}.csv')==sha for tag,sha in lock['predictions'].items())
    assert digest(BTS)==json.loads((a/'outcome_audit.json').read_text())['catalog']
    print('hashes matched',len(files),flush=True)
    return len(files)

def replay():
    n=verify()
    info,c,u,h=inputs()
    m=metadata(c,info)
    trials=[fit(day) for day in (30,60,90)]
    sed,refit=fit('sed'),fit('refit')
    feature={'free':fit('free'),'fixed':fit('fixed')}
    feature['plain']=feature['fixed']
    votes=[]
    calculate=api.stages
    def record(frame,prob):
        r=calculate(frame,prob)
        votes.append(r)
        return r
    with patch.object(api,'stages',record):
        q=api.run(c,m,h,u,{},{},trials,sed,refit,feature,compare=True)
    old=pd.read_csv(ROOT/'automatic/forecast_assisted.csv',index_col='parent').loc[q.index]
    for name in q:np.testing.assert_allclose(q[name],old[name],rtol=1e-7,atol=1e-8,err_msg=name)
    assert len(votes)==1 and votes[0].index.equals(q.index)
    votes[0].to_csv(HERE/'votes2024.csv')
    print('replay passed',len(q),flush=True)
    (HERE/'verified.json').write_text(json.dumps(dict(files=n,matched=len(q),fields=list(q)),indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):replay()

