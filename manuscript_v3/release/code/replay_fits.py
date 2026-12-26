"""Post hoc / exploratory, using only opened training and confirmation projections."""
import pandas as pd,numpy as np,ast,json,hashlib,sys
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesClassifier
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
D=Path('source_snapshot/host_dev')
C=D/'confirmation'
T=Path('source_snapshot/tail_physical')
R=Path('../risk_control/run')
O=Path('results')
P=json.loads((T/'P_CONFIG.json').read_bytes())
for fn,defs in [('fit.py',['learn','margin']),('common.py',['xpart'])]:
    path=T/'E'/fn
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((D/'a_cv/receipt.json').read_bytes())['gate_e_copy'][fn]
    tr=ast.parse(path.read_bytes())
    tr.body=[b for b in tr.body if isinstance(b,ast.FunctionDef) and b.name in defs]
    exec(compile(tr,str(path),'exec'),globals())

d=np.load(O/'derived.npz',allow_pickle=False)
q=pd.read_csv(O/'opened.csv',float_precision='round_trip')
y=pd.Series(d['labels'])
spec=json.loads((O/'fit.json').read_bytes())
with threadpool_limits(1):
 for name,info in spec.items():
    base=name if name in ['day14','day30','empirical'] else 'PR'
    x=pd.DataFrame(d[base],columns=spec[base]['features'])[info['features']]
    nt=len(y)
    keep=d[base+'_ok'][nt:] & q.admit.to_numpy()
    model=learn(x.iloc[:nt],y,'P0prime',82037,P)
    v=margin(model,x.iloc[nt:].loc[keep])
    assert np.array_equal(keep,q[name].notna())
    np.testing.assert_allclose(v,q.loc[keep,name],rtol=1.e-8,atol=1.e-8)
    print(name,len(v),'scores verified')
