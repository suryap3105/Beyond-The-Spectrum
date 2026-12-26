"""Rerun tables in a fresh directory. The costly seed generation is separately reproducible."""
from work import *
import importlib
from importlib.metadata import version
def execute(out):
    sys.path.insert(0,str(ROOT/"R3"))
    tmp=Path(tempfile.mkdtemp(prefix="r3-verify-",dir=ROOT/"runs/tmp"))
    rows=[]
    for tag,modname,func in [("leakage","leakage","execute"),("sensitivity","robust","execute"),("explanation","ablation","execute"),
                    ("multiplicity","multiple","execute"),("reviewer","review_list","execute"),("stability","stability","execute"),
                    ("figures","figures","execute"),("verification","crosscheck","check")]:
        mod=importlib.import_module(modname)
        require(Path(mod.__file__).resolve()==ROOT/"R3"/(modname+".py"),"Wrong module")
        print("Replaying",tag,flush=True)
        path=tmp/tag
        path.mkdir()
        getattr(mod,func)(path)
        orig=OUT/tag
        require(json.loads((orig/"run.json").read_text())["status"]=="ok","Stage failed")
        names=sorted(f.name for f in orig.iterdir() if f.name not in ("run.json","result.json"))
        require(names==sorted(f.name for f in path.iterdir()),tag+" inventory")
        for name in names:
            a,b=sha(orig/name),sha(path/name)
            require(a==b,tag+" "+name)
            rows.append(dict(stage=tag,file=name,original=a,replay=b,match=True))
    save(out,"matches",rows)
    write(out/"versions.json",json.dumps(dict(Python=sys.version,**{k:version(k) for k in
        ["lightgbm","scikit-learn","numpy","pandas","scipy","pyarrow","statsmodels","matplotlib"]}),indent=2))
    print("Replayed",len(rows),"files",flush=True)
if __name__=="__main__":
    with run("replay") as out:execute(out)
