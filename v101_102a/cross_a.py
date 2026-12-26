"""Cross fitted scores, calibration and thresholds as a diagnostic only. No threshold tuning."""
from assess_a import *
from itertools import product

def crossed():
    # Order 0 = original, 1 = recovered information plus sparse training.
    # Reuse parameters exactly. Mismatched parameter sets need not satisfy the cut budget.
    y=K.y
    scores={}
    rules={}
    for k in range(5):
        b=U.read(F/f'v{k:02}.npz')
        rows=b['ix']
        raw=dict(zip(b['keys'],b['raw']))
        par=dict(zip(b['keys'],b['params']))
        saved=dict(zip(b['keys'],b['values']))
        for branch in POL:
            key=[branch+'__baseline',branch+'__both']
            for i,j,l in product(range(2),repeat=3):
                name=(branch,i,j,l)
                q=U.T.predict(Y.raw3(raw[key[i]]),0,2,par[key[j]][:2])
                cut=par[key[l]][2]
                a=Y.decide(q[-len(rows):],cut)
                if i==j==l:np.testing.assert_allclose(a,saved[key[i]],rtol=0,atol=1.e-9)
                scores.setdefault(name,np.full((N,4),np.nan))[rows]=a
                n=len(b['cal'])
                rules.setdefault(name,[]).append(Z.feasible(y[b['cut']],q[n:n+len(b['cut']),2]>=cut))
    report=[]
    for group in ['sparse','combined']:
        sel=K.group_masks()[group]
        for name,a in scores.items():
            assert np.isfinite(a).all()
            branch,i,j,l=name
            m=U.metric(y[sel],a[sel])
            report.append(dict(group=group,branch=branch,score=i,calibration=j,cut=l,
                               infeasible_folds=5-sum(rules[name]),**m))
    return pd.DataFrame(report)
if __name__=='__main__':
    W.init()
    check('forecast')
    table=crossed()
    table.to_csv(R/'crossed.csv',index=False)
    print(table.query("group=='sparse'")[['branch','score','calibration','cut','infeasible_folds','TP','FP','AP']].round(4).to_string(index=False))
