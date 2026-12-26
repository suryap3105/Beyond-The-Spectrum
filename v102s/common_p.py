"""Local historical development and retrospective audit. No protected observations."""
from sky_p import P,R,S,ROOT,D,J,sys,pd,np,json,hashlib
import joblib
sys.path.insert(0,str(J))
from shared import T,B,C,V,df,metric,ranks,GATES,evaluate,splitcheck
from views import roles
from experiment import score
A=J/'results'
N=4577
MAIN=4178
R.mkdir(exist_ok=True)
def cohort():
    h=df(A/'joint_parents.csv')
    z=df(D/'sources/coordinates.csv').query("cohort=='retrospective'")
    assert len(h)==N and len(z)==2063 and h.index.is_unique and h.parent.is_unique and not set(h.index)&set(z.index)
    assert h.source.iloc[:MAIN].eq('BTSbot').all() and h.source.iloc[MAIN:].eq('ALeRCE').all()
    return h,z
def dump(x,name):x.to_csv(R/(name+'.csv'),index=False)
