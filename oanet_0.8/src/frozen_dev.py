from approved import *
from phase4 import development
import pandas as pd
from scipy.special import expit
from frozen_check import verify
def infer():
    verify()
    meta=pd.read_csv(OUT/"development_membership.csv").query("role=='validate'").copy()
    q=development()
    ids=set(meta.loc[meta.hb_clear,"oid"])
    x=q[q.oid.isin(ids)&q.ebv.between(0,1)]
    (ROOT/"runs/tmp").mkdir(exist_ok=True)
    x[["oid","peak_year","ebv","trigger","pid","mjd","band","flux","sigma"]].to_csv("runs/tmp/native_dev.csv",index=False,float_format="%.17g")
    env={k:v for k,v in os.environ.items() if not k.startswith(("PYTHON","__PY","_PYTHON"))}
    subprocess.run([str(P/".venv-v10/Scripts/python.exe"),"-E","-B","-X","utf8","src/native.py"],env=env,check=True)
    a=pd.read_csv(OUT/"native_development.csv",float_precision="round_trip")
    assert set(a.oid)==set(x.oid)
    z=meta.merge(a,how="left",on="oid",validate="one_to_one")
    z["reason"]="supported"
    z.loc[~z.supported.eq(True),"reason"]="native abstention"
    z.loc[~z.oid.isin(x.oid),"reason"]="extinction unavailable or outside domain"
    z.loc[~z.hb_clear,"reason"]="training or selection manifest or missing extinction"
    cuts=json.loads((ARCH/"configuration/thresholds.json").read_text())
    for key,arm in zip("AB","HB"):
        z[arm+"_call"]=z[arm].gt(cuts[key]["binding"])
        z[arm]=expit(z[arm])
    save(z,"frozen_dev.csv")
    summary=z.groupby(["fold","reason"]).agg(n=("oid","size"),Ibc=("family",lambda x:x.eq("Ibc").sum())).reset_index()
    save(summary,"HB_coverage.csv")
    print(summary.to_string(index=False))
if __name__=="__main__":
    approved()
    with run(5,"5.1",PLAN):infer()
