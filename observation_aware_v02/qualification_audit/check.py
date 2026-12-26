"""Execute the sealed v1.0.1 rank and cluster code on synthetic audit fixtures."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import screen
sys.path.insert(0,str(screen.Q))
import outcomes as stats
import rotations
import clusters
from scipy.stats import betabinom
import numpy as np
import pandas as pd


def ranks(out):
    frame=pd.DataFrame(dict(parent=[str(i) for i in range(1501)],truth=["Ia"]*1500+["Ibc"],cohort="calibration"))
    frame.index=pd.Index("object"+frame.parent,name="oid")
    scores=pd.DataFrame({m:np.arange(1501,dtype=float) for m in "ABCD"},index=frame.index)
    result=[]
    for ties in [False,True]:
        if ties:
            scores.iloc[1483:1489]=1485.
        cal=rotations.calibrate(frame,scores,rotations.recipe())
        calls=rotations.decisions(scores,scores,cal)
        for arm in "ABCD":
            evidence=next(r for r in cal["order_statistics"] if r["model"]==arm and r["budget"]=="binding")
            chosen=calls["independent_five_rotation","binding",arm]
            assert evidence["rank"]==15 and evidence["allowance"]==14 and evidence["threshold"]==1485
            assert chosen.iloc[:1500].sum()==evidence["above"]==(11 if ties else 14)
            assert evidence["ties"]==(6 if ties else 1) and not chosen[scores[arm]==1485].any()
            assert abs(evidence["expected_continuous_exceedance"]-15/1501)<1.e-14
            result.append(dict(case="tie" if ties else "distinct",**evidence))
    screen.save(out/"rank_checks.csv",result)
    screen.save(out/"conventions.csv",[dict(rank=k,maximum_alerts=k-1,mean_FPR=k/1501,
                              pass_FPR=betabinom.cdf(38,2200,k,1501-k)) for k in [15,16]])


def compare(out):
    # Concentrated successes and failures give a visibly different host-block interval.
    y=np.r_[np.ones(100,bool),np.zeros(2200,bool)]
    b=np.r_[np.arange(100)<65,np.arange(2200)<24]
    h=np.r_[np.arange(100)<40,np.arange(2200)<20]
    records=[]
    base=stats.compare(y,b,h)
    for label,keys in [("singletons",np.arange(len(y))),("shared",np.arange(len(y))//10)]:
        x=base.copy()
        clusters.adjust(x,y,b,h,keys,stats.P)
        if label=="singletons":
            for key in base:assert x[key]==base[key]
        else:
            for key in ["sensitivity_low","FPR_low","standardized_precision_083_low","observed_precision_low"]:
                assert x[key]<base[key],key
            for key in ["sensitivity_high","FPR_high","FPR_upper95","standardized_precision_083_high","observed_precision_high"]:
                assert x[key]>base[key],key
            # Independently reproduce the bootstrap directly on host multiplicities.
            mat=np.stack([y,~y,b&y,b&~y,b&y&~h,h&y&~b,b&~y&~h,h&~y&~b],axis=1)
            blocks=mat.reshape(-1,10,8).sum(axis=1)
            patterns,num=np.unique(blocks,axis=0,return_counts=True)
            g=np.random.default_rng(8041).multinomial(len(blocks),num/len(blocks),size=2000)
            totals=g@patterns
            t=totals[:,2]/totals[:,0]
            f=totals[:,3]/totals[:,1]
            ppv=.083*t/(.083*t+.917*f)
            for key,arr,p in [("sensitivity_low",t,.025),("FPR_upper95",f,.95),
                               ("standardized_precision_083_low",ppv,.025)]:
                assert np.isclose(np.quantile(arr,p),x[key])
        records.append(dict(fixture=label,**x))
    screen.save(out/"host_bounds.csv",records)


if __name__=="__main__":
    dest=Path(sys.argv[1])
    dest.mkdir()
    ranks(dest)
    compare(dest)
    print("Passed production rank, ties, calls, host sensitivity, FPR and precision checks.")
