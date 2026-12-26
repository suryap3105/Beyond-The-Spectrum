"""Portable cross-check against the intact unapproved reference. No filesystem access to real scores."""
import gzip,json,sys,unittest
from pathlib import Path
from decimal import Decimal, localcontext
from fractions import Fraction as F
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
S=Path(__file__).resolve().parents[1]/"statistics"
sys.path.insert(0,str(S))
import coverage_report as c
import exact_reference as exact
import robust_bound as rb
v=c.v

def frame(prefix,z,hosts,subtypes):
    return pd.DataFrame(dict(parent=[f"{prefix}{i}" for i in range(len(z))],host=hosts,subtype=subtypes,
        host_verified=[bool(h) for h in hosts],H=z[:,0],B=z[:,1],regime="fixture"))

def fixture(kind,seed):
    rng=np.random.default_rng(seed)
    n=3000;blocks=c.pattern(n,"unequal")
    cal=rng.normal(size=(n+1,2))
    hosts=["cluster"+str(i) for i,b in enumerate(blocks) for _ in range(b)]
    u=2 if kind=="missing" else 0
    if u:hosts[-u:]=[""]*u
    known=tuple(Counter(hosts[:n-u]).values())
    cats=np.arange(180)%5
    tags=[v.POSITIVES[i] for i in cats]+[v.P["negative_types"][i%7] for i in range(2200)]
    z=rng.normal(size=(2380,2))
    z[:180]+=np.array([.5,3.6] if seed%2 else [2.5,1.2])
    if kind=="ties":cal=np.round(cal);z=np.round(z)
    original=v.evaluate(frame("c",cal,hosts+["sentinel"],["normal"]*n+["Ib"]),
                        frame("q",z,["eval"+str(i) for i in range(len(z))],tags))
    k=c.compare(known,u)[0]["maximum"]
    cut=np.partition(cal[:n-u],-k,axis=0)[-k]
    a,b=(z[:180]>cut).T
    f=z[180:,1]>cut[1]
    auc=[roc_auc_score(np.arange(len(z))<180,x,max_fpr=v.LIMIT) for x in z.T]
    checks=c.prior.gate(b,a,f,cats,auc[1]>auc[0])
    return (original["calibration"]["rank"]==k and [original["calibration"][arm]["cut"] for arm in ("H","B")]==cut.tolist()
            and list(original["checks"].values())==list(checks) and len(checks)==10 and original["FP"]==f.sum()
            and original["TP"]==b.sum() and (original["status"]=="DESIGN_CRITERIA_MET")==all(checks))

class Reference(unittest.TestCase):
    def test_anchors(self):
        c.pin()
        self.assertEqual(v.P["operator"],">")
        self.assertEqual(2*F(1,200)+8*F(1,200),F(1,20))
    def test_counterexample(self):
        b=c.pattern(1500,"unequal")
        self.assertEqual(Counter(b),{1:614,2:56,4:56,10:55})
        q=F(1500*32,1410*550)
        self.assertEqual(exact.discrete(b,exact.allocation(b,"large"),8),(1-q)**55)
        self.assertGreater((1-q)**55,F(1,200))
        self.assertEqual(c.compare(b)[0],dict(event=15,maximum=0,robust=0))
    def test_all_bounds(self):
        data=json.loads(gzip.decompress((S/"certified/witnesses.json.gz").read_bytes()))
        self.assertEqual(len(data),62)
        with localcontext() as ctx:
            ctx.prec=110
            for name,w in data.items():
                self.assertTrue(rb.verify(w),name)
                if w["status"]=="withheld":
                    self.assertEqual(w["rank"],0)
                    continue
                x=Decimal(w["x"]);mu=Decimal(w["mu"])
                log=(1-max(w["rank"],1))*x.ln()-mu*w["n"]*32/1410
                for b,n in Counter(w["sizes"]).items():
                    d=1-x**b
                    q=min(Decimal(1),max(Decimal(0),1/d-1/(mu*b)))
                    log+=n*((1-d*q).ln()+mu*b*q)
                self.assertLessEqual(log.exp(),Decimal(w["upper"])+Decimal("1e-90"),name)
    def test_full_enumeration(self):
        sizes=(1,2,1,4,7,3,1)
        p=[F(i,6) for i in range(7)]
        for k in range(1,sum(sizes)+2):
            self.assertEqual(exact.discrete(sizes,p,k),exact.enumerate_tail(sizes,p,k))
for kind in ("usual","missing","ties"):
    for seed in range(4):
        def compare(self,k=kind,i=seed):
            self.assertTrue(fixture(k,i))
        setattr(Reference,f"test_reference_{kind}_{seed}",compare)
if __name__=="__main__":unittest.main()
