"""Run the comparison in a new output directory. No external data or fitting."""
from adversarial import *
from exact_reference import discrete
import gzip,pandas as pd
from fractions import Fraction as F
def summarize(d):
    result=[]
    for (s,n,m),g in d.groupby(["scenario","n","method"],sort=False):
        result.append(dict(scenario=s,n=n,method=m,trials=len(g),diagnostic_rank=g.diagnostic_rank.iloc[0],
          usable_rank=g.admissible_rank.iloc[0],floors=g.floors.sum(),drift_flags=g.drift.sum(),
          incomplete=(g.status=="INCOMPLETE").sum(),failed=(g.status=="FAIL").sum(),met=g.joint.sum(),
          apparent=g.would_pass.sum(),rate=g.joint.mean(),
          **{"diagnostic_"+k:g[k].mean() for k in ("recall","fp_rate","precision","paired")}))
    return result
def run(out):
    pin();out.mkdir(parents=True)
    evidence={};rows=[];trials=[]
    for n in (1500,2000,3000,4500,6000,9000,12000):
        for layout in ("iid","sparse","pairs","unequal","ten","giant"):
            b=pattern(n,layout);ranks,c=compare(b)
            key=f"{n}/{layout}"
            evidence[key]=c
            for mode in (["equal","large","small","mixed"] if layout=="unequal" else ["equal"]):
                risk=allocation(b,mode)
                for method,k in ranks.items():
                    p=discrete(b,risk,k) if k else None
                    if method!="event" and p is not None:assert p<=F(1,200)
                    rows.append(dict(n=n,layout=layout,risk=mode,method=method,rank=k,exact_tail=float(p) if k else None))
    prior.write(out,"tails.csv",rows)
    for n in (1500,3000):
        for s in SCENARIOS:
            for i in range(200):trials.extend(draw(n,s,i))
        print(n,len(trials),flush=True)
    for (b,u,ok),key in extra_inputs().items():
        evidence[key]=compare(b,u,ok)[1]
    d=pd.DataFrame(trials)
    prior.write(out,"trials.csv.gz",d)
    prior.write(out,"summary.csv",summarize(d))
    (out/"witnesses.json.gz").write_bytes(gzip.compress(json.dumps(evidence,allow_nan=False,sort_keys=True).encode(),mtime=0))
def extra_inputs():
    keys={}
    for n in (1500,3000):
        for s in SCENARIOS:
            count=n-50 if s in ("missing_data","combined") else n
            layout={"giant":"giant","merge":"ten","split":"iid","combined":"iid","independent":"iid"}.get(s,"unequal")
            u=inputs(n,s)[-1];b=pattern(count,layout)
            if u:b=tuple(map(int,np.bincount(np.repeat(np.arange(len(b)),b)[:-u])))
            for known in {True,s not in BAD}:
                keys[(b,u,known)]=f"simulation/{n}/{s}/{known}"
    return keys
if __name__=="__main__":
    from fractions import Fraction as F
    run(Path(sys.argv[1]) if len(sys.argv)>1 else D/"statistics"/"certified")
