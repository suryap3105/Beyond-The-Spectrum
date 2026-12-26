"""Exploratory numerical convergence check. No archive identities, no labels for reconstruction."""
from common_p import *
from fit_p import bank,summary_grid,summarize,FIELDS
def run():
    C.verify(R/'design_seal.json');C.verify(R/'forecast_seal.json')
    p=dict(np.load(R/'base.npz'))
    g=bank(1027991,12);feat=summary_grid(g)
    cs=joblib.load(R/'curves.joblib')[:N];lim=joblib.load(R/'limits.joblib')[:N]
    f=np.full((N,len(FIELDS)),np.nan)
    for i,(d,l,t,ebv) in enumerate(zip(cs,lim,p['trig'],p['dust'])):
        v=d.copy();v[:,0]-=t
        f[i]=summarize(v,l,ebv,g,feat)[1][0]
        if i%800==0:print('Resolution check',i,flush=True)
    np.savez_compressed(R/'dense_grid.npz',fit=f,ids=p['ids'][:N],names=FIELDS)
if __name__=='__main__':run()
