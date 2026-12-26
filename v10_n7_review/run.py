"""Offline N7 runner. Each stage runs in a fresh process to isolate legacy imports."""
import os,sys,subprocess,uuid
from pathlib import Path

W=Path(__file__).resolve().parent
STAGES="common7 events7 errors7 temporal7 model7 evaluate7 bands7 predict7 report7 test7 verify7".split()

def main(mode):
    env=dict(os.environ)
    env.pop("N7_OUTPUT",None)
    env.pop("N6_OUTPUT",None)
    if mode=="replay":
        dest=W/"replays"/uuid.uuid4().hex
        env["N7_OUTPUT"]=str(dest)
    elif mode in ("verify","record"):
        dest=W/"results"
    else:raise SystemExit("Use record, replay or verify")
    print(mode,dest,flush=True)
    for stage in (STAGES if mode!="verify" else STAGES[-2:]):
        print("Running",stage,flush=True)
        cmd=[sys.executable,"-B","-X","utf8",str(W/(stage+".py"))]
        if stage=="verify7":cmd.append(mode)
        subprocess.run(cmd,cwd=W.parent,env=env,check=True)

if __name__=="__main__":
    if len(sys.argv)!=2:raise SystemExit("Use record, replay or verify")
    main(sys.argv[1])
