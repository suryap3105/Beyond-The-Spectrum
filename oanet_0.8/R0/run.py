"""One development-only diagnostic command. Output directories are never reused."""
from core import *
from support import vector_audit,tie_census,boundary
from controls import controls
import tempfile

def main():
    for path in ("R0",str(CONFIG),C["plan"]):
        require(not git("status","--porcelain","--",path),"First commit "+path)
    if sys.argv[1:]==["--replay"]:
        (ROOT/"runs/tmp").mkdir(exist_ok=True,parents=True)
        out=Path(tempfile.mkdtemp(prefix="r0-",dir=ROOT/"runs/tmp"))
    elif sys.argv[1:]==["--record"]:
        out=ROOT/"R0/evidence"
        out.mkdir(exist_ok=False)
    else:raise ValueError("Use --record once or --replay for a new temporary output tree")
    print(out,flush=True)
    with logged(out,"R0-inputs"):
        cfg=inventory(out)
        t,x=cohort()
    for name,fn in [("R0-1-vector",lambda:vector_audit(t,x,cfg,out)),("R0-1-ties",lambda:tie_census(t,out)),
          ("R0-1-boundary",lambda:boundary(t,x,cfg,out)),("R0-2-controls",lambda:controls(t,out))]:
        with logged(out,name):fn()
        print(name,"ok",flush=True)
    if Path("R0/transfer.py").is_file():
        from transfer import compare
        with logged(out,"R0-3-transfer"):compare(t,out)
    if Path("R0/ledger.py").is_file():
        from ledger import paths
        with logged(out,"R0-5-ledger"):paths(out)
    if Path("R0/report.py").is_file():
        from report import report
        with logged(out,"R0-report"):report(out)
    if Path("R0/checks.py").is_file():
        from checks import check
        with logged(out,"R0-tests"):check(t,out)
    print("Complete",out,flush=True)
if __name__=="__main__":main()
