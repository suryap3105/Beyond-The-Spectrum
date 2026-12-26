"""Independent checks of recorded intervals, report regeneration and local links."""
from base import *
import re
from statsmodels.stats.proportion import proportion_confint

def execute(out):
    sys.path.insert(0,str(ROOT/"R1"))
    import report
    receipts=[]
    for mode,files in (("record",OUT.glob("*/run.json")),("scratch",(ROOT/"runs/tmp").glob("r1-*/*/run.json"))):
        for file in files:
            meta=json.loads(file.read_text())
            if meta.get("sha256")==PIN and meta["task"]!="validation":
                require(meta["status"]=="ok",str(file))
                receipts.append({"mode":mode,**meta})
    save(out,"RUNLOG",pd.DataFrame(receipts).sort_values("utc"))
    path=OUT/"review/R1_report.md"
    require(path.name=="R1_report.md","Report name")
    (ROOT/"runs/tmp").mkdir(exist_ok=True,parents=True)
    dest=Path(tempfile.mkdtemp(prefix="r1-text-",dir=ROOT/"runs/tmp"))
    report.execute(dest)
    require(sha(dest/path.name)==sha(path),"Report regeneration")
    links=[x for x in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding="utf8")) if not x.startswith("https://")]
    for link in links:
        q=(path.parent/link).resolve()
        require(q.is_relative_to(ROOT) and q.is_file(),link)
    checks={}
    for name in ("pr_curves","seasonal_path"):
        q=read(OUT/"capacity",name)
        for tag,n in [("precision","reviewed"),("recall","Ibc")]:
            s=q[q[n].gt(0)]
            a,b=proportion_confint(s.TP.to_numpy(),s[n].to_numpy(),method="wilson")
            require(np.allclose(s[tag+"_low"],a,rtol=0,atol=1e-12)
                and np.allclose(s[tag+"_high"],b,rtol=0,atol=1e-12),name+" "+tag)
            checks[name+"_"+tag]=len(s)
    for folder,table,value,den,field in [
       ("capacity","budget","TP","reviewed","precision_pct"),
       ("capacity","budget","TP","Ibc","recall_pct"),
       ("capacity","budget","TP","slots","Ibc_per_100_slots"),
       ("capacity","distinct","tied","N","share"),
       ("capacity","boundary","within_group","N","group_mass_pct"),
       ("feasibility","support","available","N","pct")]:
        s=read(OUT/folder,table)
        s=s[s[den].gt(0)]
        a,b=proportion_confint(s[value].to_numpy(),s[den].to_numpy(),method="wilson")
        expected=np.c_[s[value]/s[den],a,b]*100
        reported=np.array([re.findall(r"[0-9]+\.[0-9]+",v) for v in s[field]],float)
        require(np.allclose(expected,reported,rtol=0,atol=.005000001),field)
        checks[table+"_"+field]=len(s)
    data=dict(report_sha256=sha(path),regenerated=True,local_links=len(links),interval_counts=checks,
              Wilson_intervals_verified=sum(checks.values()),logged_prior_runs=len(receipts))
    write(out/"audit.json",json.dumps(data,indent=2))
    print(data)

if __name__=="__main__":
    with run("validation") as out:execute(out)
