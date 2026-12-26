"""Second numerical calculation of development decision differences and artifact provenance."""
from common import run, OUT, save, subprocess, ROOT, REP, SEED, Path, json
from recall_policy import guard, PROPOSED, digest, AMENDMENT
import pandas as pd
import numpy as np
import hashlib

def crosscheck():
    base=guard()
    candidate=json.loads(Path(PROPOSED).read_text())
    pins={**candidate["files"],**base["final"]["artifacts"],**base["baseline"]["artifacts"],
          PROPOSED:Path("preregistration/recall_candidate.sha256").read_text().split()[0]}
    proof=[]
    for filename,expected in pins.items():
        blob=subprocess.check_output(["git","show","HEAD:"+filename],cwd=ROOT)
        checked_in=hashlib.sha256(blob).hexdigest()
        disk=digest(filename)
        if not checked_in==disk==expected:raise ValueError(filename)
        proof.append(dict(path=filename,digest=disk,git=checked_in,match=True))
    save(pd.DataFrame(proof),"recall_pins.csv")
    z=pd.read_csv(OUT/"recall_development.csv").sort_values("parent")
    expected=pd.read_csv(OUT/"recall_differences.csv")
    checks=[]
    for scope,start in (("primary",2020),("prior_available",2021)):
        s=z[z.fold.ge(start)]
        y=s.y.to_numpy(bool)
        a=s.final_new.to_numpy(bool)
        b=s.final_old.to_numpy(bool)
        v=s.baseline_new.to_numpy(bool)
        def ratio(x,y):return x/y if y else np.nan
        def score(x,truth):
            k=(x&truth).sum()
            return np.array([ratio(k,truth.sum()),ratio(k,x.sum()),x.mean()])
        def delta(ids):
            truth=y[ids]
            aug=score(a[ids],truth)
            return np.r_[aug[1]-truth.mean(),aug-score(b[ids],truth),aug-score(v[ids],truth)]
        rng=np.random.default_rng(SEED)
        boot=np.stack([delta(rng.integers(len(s),size=len(s))) for _ in range(REP)])
        point=delta(np.arange(len(s)))
        order=["precision_minus_prevalence"]+[k+"_minus_"+ref for ref in ("final_old","baseline_new") for k in ("recall","precision","workload")]
        for j,name in enumerate(order):
            target=expected[expected.scope.eq(scope)&expected.contrast.eq(name)].iloc[0]
            valid=np.isfinite(boot[:,j])
            if valid.sum()!=target.valid:raise ValueError("Draw mismatch")
            new=np.r_[point[j],np.quantile(boot[valid,j],[.025,.975])]
            old=np.array([target.value,target.low,target.high])
            np.testing.assert_allclose(new,old,rtol=0,atol=1.e-12)
            checks.append(dict(scope=scope,contrast=name,valid=valid.sum(),max_abs_difference=max(abs(new-old)),passed=True))
    save(pd.DataFrame(checks),"recall_bootstrap_check.csv")
    print(len(pins),"Git/disk hashes and",len(checks),"point/interval comparisons passed")

if __name__=="__main__":
    with run("verification","recall-crosscheck",AMENDMENT):crosscheck()
