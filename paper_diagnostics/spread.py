"""Retrospective temporal leverage test only. Uses future length, never a feasible scheduler."""
from pathlib import Path
import numpy as np,pandas as pd,joblib,sys
P=Path(__file__).resolve().parent;root=P.parent
sys.path.insert(0,str(root/'v101_102d_replication'))
from common_d import B,G,U,V
def run():
    data=U.read(root/'v101_102e/results/repair_oof.npz')
    h=pd.read_csv(root/'v101s/results/joint_parents.csv',index_col=0,float_precision='round_trip').loc[data['ids']]
    assert (h.quality==~data['sp']).all()
    curves=joblib.load(U.U/'curves.joblib');ll=joblib.load(U.U/'limits.joblib')
    ix=np.flatnonzero(~data['sp']);n=len(ix)
    x=np.empty((n,121),'f4');z=np.empty((n,69),'f4')
    keep=np.zeros(n,bool);nights=[];span=[];nobs=[];pairs=[]
    for j,i in enumerate(ix):
        whole=curves[i];first=whole[:7]
        pts=[]
        for band in (0,1):
            nband=sum(first[:,1]==band);ixb=np.flatnonzero(whole[:,1]==band)
            if nband==0:continue
            if nband==1:pts.append(ixb[0] if ixb[0]==0 else ixb[-1])
            else:pts.extend(ixb[np.rint(np.linspace(0,len(ixb)-1,nband)).astype(int)])
        d=whole[sorted(pts)].copy();e=h.MWEBV.iloc[i]
        assert (d[0]==whole[0]).all() and sum(first[:,1])==sum(d[:,1]) and len(set(pts))==7
        assert len(d)==7 and np.all(np.diff(d[:,0])>=0)
        assert abs(d[0,0]-h.trigger.iloc[i])<1e-5 and np.all(ll[i][:,0]<0)
        nobs.append(len(curves[i]));span.append(np.ptp(d[:,0]));nights.append(len(np.unique(np.floor(d[:,0]))))
        pairs.append(len(V.pairs(d,e)))
        if B.usable(d):
            keep[j]=True;x[j],z[j]=G.vec(d,ll[i],e)
        if (j+1)%600==0:print(j+1,flush=True)
    short=np.full((n,4),np.nan);short[:,3]=-1
    for k in range(5):
        saved=U.read(U.F/f'fold{k:02}.npz')
        use=np.isin(ix,saved['ix'])&keep
        assert np.all(h.fold.values[ix[use]]==k)
        short[use]=G.frozen(k,x[use],z[use])['conditional']
        r=np.flatnonzero(use)[0];i=ix[r]
        u,v=G.vec(curves[i],ll[i],h.MWEBV.iloc[i])
        np.testing.assert_allclose(G.frozen(k,u[None],v[None])['conditional'][0],data['frozen'][i],rtol=0,atol=1e-8)
    assert np.all((short[:,3]>=0)==keep)
    a=h.iloc[ix][['truth','fold','source','subtype']].copy()
    a['span7']=span;a['nights7']=nights;a['pairs7']=pairs;a['total']=nobs
    rows=[]
    for name,v in [('spread7',short),('all',data['frozen'][ix])]:
        for j,field in enumerate(['pIa','pII','pIbc','decision']):a[name+'_'+field]=v[:,j]
        for group,b in [('enrolled',np.ones(n,bool)),('common',keep)]:
            rows.append(dict(view=name,group=group,**U.metric(data['y'][ix][b],v[b])))
    t=pd.DataFrame(rows);t.to_csv(P/'spread_comparison.csv',index=False)
    a.to_csv(P/'spread_pairs.csv')
    print(t[['group','view','enrolled','supported','Ibc','supported_Ibc','TP','FP','AP','low','macro_F1','loss']].round(4).to_string(index=False))
if __name__=='__main__':run()
