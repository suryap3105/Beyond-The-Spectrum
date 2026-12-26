"""Offline invariants and exact prediction replay. No reserve outcomes."""
from metrics_c import *
from prepare_c import data
from budget_c import choose,OPTIONS
from fresh_c import jobs
from paper_c import screen
def read(name):return pd.read_csv(R/(name+'.csv'),float_precision='round_trip')
def main():
    verify()
    C.verify(R/'design_seal.json');C.verify(R/'forecast_seal.json')
    h,a,d,e=data();y=h.truth.map(B.codes).to_numpy(int);q=h.quality.values
    x,ids=matrix()
    assert np.array_equal(ids,h.index.append(a.index)) and h.parent.is_unique
    assert len(a)==794 and sum(a['sparse'].eq(True))==369
    assert not B.veto(a.assign(parent=df(R/'external_labels.csv').parent),h.assign(aliases=h.index+'|'+h.parent)).any()
    s=df(R/'external_screen.csv')
    assert len(s)==1163 and s.receipt.isna().all()
    assert not df(R/'external_labels.csv').truth.eq('Ibc').any()
    for names,end,query,p in jobs(sorted(s.index)):
        entry=json.loads(p.with_suffix('.json').read_text())
        assert B.sha(p)==entry['sha256'] and end==60675 and entry['ids']==names and hashlib.sha256(query.encode()).hexdigest()==entry['query_hash']
    assert all(l[:,0].min(initial=0)>=-60 and (l[:,0]<0).all() and len(v)>0 and v[-1,0]-v[0,0]<=90+1e-7 and v[-1,0]<60675 and B.usable(v) for v,l in d)
    assert np.isfinite(e).all()
    seen=[]
    for k in range(32):
        tr,ca,th,ix=part(k)
        with np.load(F/f'rot{k:02}.npz') as b,np.load(U/'rotations'/f'rot{k:02}.npz') as old:
            assert np.array_equal(ix,b['ix'])
            if k<5:seen.extend(ix)
            for name in ['gr','observer']:
                assert np.allclose(b[name],old[name],atol=1.e-9,rtol=0)
            for name in b['names']:
                assert np.isfinite(b[name]).all() and np.allclose(b[name][:,:3].sum(axis=1),1.)
    assert sorted(seen)==list(range(N))
    m=read('development_metrics').set_index(['group','key'])
    with np.load(R/'development.npz') as b:
        assert np.array_equal(b['ids'],h.index)
        for name in TAGS+EXTRA:
            for label,sel in [('combined',np.ones(N,bool)),('sparse',~q),('well',q)]:
                for k,val in metric(y[sel],b[name][sel]).items():
                    assert np.isclose(val,m.at[(label,name),k],equal_nan=True),(name,k)
    assert read('refits').rep.nunique()==25 and read('peak_refits').rep.nunique()==25
    assert len(read('effects'))==15*7 and not read('selection').advance.any()
    for group in ['fields','sectors','original']:
        with np.load(R/(group+'.npz')) as f:
            assert np.array_equal(f['ids'],h.index[:len(f['ids'])])
            assert all(np.isfinite(f[k]).all() for k in f.files if k!='ids')
    s=read('color_residuals');assert s.i.is_unique and len(s)==4581
    assert all(row.night>np.floor(d[row.i][0][0,0]) for row in s.itertuples())
    assert np.array_equal(s.i>=N,s.outside)
    paper=read('paper_comparison')
    safe=screen()
    assert paper.object_id.is_unique and set(paper.object_id)<=set(safe.index)
    assert not (safe.hit_protected|safe.hit_v97|safe.hit_archive|safe.hit_other).any()
    assert paper.n.le(8).all() and len(paper)==24
    with np.load(M/'predictions.npz') as b:
        assert np.array_equal(a.index,b['ids'])
        for k,par in json.loads((M/'parameters.json').read_text()).items():
            v=score(infer(k,joblib.load(M/(k+'.joblib')),x[k][N:]),np.array(par))
            assert np.allclose(v,b[k],rtol=0,atol=1.e-9)
            assert int(sum(v[:,3]==2))==read('external_fp').query("group=='all' and key==@k").FP.iat[0]
    plan=dict(np.load(R/'budget.npz'));calls=dict(np.load(R/'budget_calls.npz'))
    assert np.array_equal(plan['i'],calls['i']) and plan['ok'].all()
    assert len(set(plan['i']))==len(plan['i'])==3288 and list(plan['names'])==OPTIONS
    for i,b in zip(plan['i'],plan['plans']):
        v=d[i][0];z=b[:,b[0]>=0]
        assert (z[:,0]==0).all() and (z>=0).all()
        assert all(np.array_equal(np.sort(v[k,1]),np.sort(v[z[0],1])) for k in z)
        assert [len(k)-len(np.unique(np.floor(v[k,0]))) for k in z]==[0,1,1,2]
    j=plan['i']<N;ix=plan['i'][j]
    assert sum(~q[ix])==254 and sum(~q[ix]&(y[ix]==2))==17
    table=read('visit_metrics').set_index(['model','group','key'])
    for model in ['gr','observer']:
        for i,k in enumerate(OPTIONS):
            for key,v in metric(y[ix],calls[model][j,i]).items():
                assert np.isclose(v,table.at[(model,'combined',k),key],equal_nan=True)
    print('Verified 32 rotations, 23 development policies, 10 control forecasts, 4,581 hidden colors, all equal-budget schedules and the closed promotion decision.')
if __name__=='__main__':main()
