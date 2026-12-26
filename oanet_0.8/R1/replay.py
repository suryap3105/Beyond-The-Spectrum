"""Regenerate all numerical evidence and figures from pinned inputs in a new directory."""
from base import *
import importlib
from importlib.metadata import version

def verify(out):
    sys.path.insert(0,str(ROOT/"R1"))
    (ROOT/"runs/tmp").mkdir(exist_ok=True,parents=True)
    tmp=Path(tempfile.mkdtemp(prefix="r1-offline-",dir=ROOT/"runs/tmp"))
    matches=[]
    for tag in ["age","capacity","feasibility","power","strat_power","checks","figures"]:
        print("Replaying",tag,flush=True)
        mod=importlib.import_module(tag)
        require(Path(mod.__file__).resolve()==ROOT/"R1"/(tag+".py"),tag+" module")
        mod.OUT=tmp
        path=tmp/tag
        path.mkdir()
        (mod.analyze if tag=="age" else mod.execute)(path)
        prior=OUT/tag
        meta=json.loads((prior/"run.json").read_text())
        require(meta["status"]=="ok" and meta["sha256"]==PIN,tag+" original receipt")
        names={f.name for f in prior.iterdir() if f.name!="run.json"}
        require(names and names=={f.name for f in path.iterdir()},tag+" file inventory")
        for name in sorted(names):
            a,b=sha(prior/name),sha(path/name)
            require(a==b,tag+"/"+name+" replay mismatch")
            matches.append(dict(file=tag+"/"+name,original=a,replay=b,matched=a==b))
    save(out,"replay_match",matches)
    write(out/"environment.json",json.dumps(dict(Python=sys.version,**{x:version(x) for x in
          ["numpy","scipy","pandas","statsmodels","scikit-learn","pyarrow","matplotlib"]}),indent=2))
    print("Matched",len(matches),"files, excluding run metadata",flush=True)

if __name__=="__main__":
    with run("verification") as out:verify(out)
