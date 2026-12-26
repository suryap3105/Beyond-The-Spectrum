"""Repeat just the registered development sequence from scratch. Compare all non-receipt bytes."""
import contest,diagnostics
from experiment import *
from importlib.metadata import version

def replay(out):
    tmp=Path(tempfile.mkdtemp(prefix="r2-reproduction-",dir=ROOT/"runs/tmp"))
    files=[]
    for stage in ("ladder","diagnostics"):
        path=tmp/stage
        path.mkdir()
        if stage=="ladder":contest.execute(path)
        else:diagnostics.execute(tmp/"ladder",path)
        orig=OUT/stage
        receipt=json.loads((orig/"run.json").read_text())
        require(receipt["status"]=="ok" and receipt["sha256"]==PIN,stage)
        names=sorted(f.name for f in orig.iterdir() if f.name!="run.json")
        require(names and names==sorted(f.name for f in path.iterdir()),stage+" file set")
        for f in names:
            a,b=sha(orig/f),sha(path/f)
            require(a==b,stage+" "+f)
            files.append(dict(stage=stage,file=f,original_sha256=a,replay_sha256=b,match=a==b))
    save(out,"replay",files)
    write(out/"versions.json",json.dumps(dict(Python=sys.version,**{k:version(k) for k in
        ["lightgbm","scikit-learn","numpy","pandas","scipy","pyarrow","statsmodels","matplotlib"]}),indent=2))
    print("Exact files",len(files),flush=True)
if __name__=="__main__":
    with run("replay") as out:replay(out)
