"""Run from the workspace root. No live cohort is read, created, or unblinded."""
from common8 import *
import subprocess,uuid
from concurrent.futures import ThreadPoolExecutor
def runfile(name,*args):
    subprocess.run([sys.executable,"-B","-X","utf8",str(W/name),*args],check=True,cwd=R)
def execute(mode):
    if mode=="replay":
        os.environ["N8_OUTPUT"]=str(W/"replays"/uuid.uuid4().hex)
    elif mode not in ["record","verify"]:raise SystemExit("Use record, replay or verify")
    print("Study",mode,os.environ.get("N8_OUTPUT",OUT),flush=True)
    if mode!="verify":
        runfile("start.py")
        # Only two isolated readers at a time. They never touch the future reserve.
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks=[pool.submit(runfile,f+".py") for f in ["inventory","inference","transfer","channels","bands"]]
            for job in tasks:job.result()
        runfile("diagnostics.py")
    runfile("test_n8.py")
    runfile("verify.py",mode)

if __name__=="__main__":
    if len(sys.argv)!=2 or os.environ.get("N8_OUTPUT"):raise SystemExit("Use run.py record|verify|replay, without output overrides")
    execute(sys.argv[1])
