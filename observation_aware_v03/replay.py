"""Rebuild in fresh directories. Use only archived inputs and compare before advancing."""
from pathlib import Path
import tempfile,sys,subprocess
from sources import D,sha


def run():
    with tempfile.TemporaryDirectory(prefix="osc-replay-") as temp:
        for stage in ["archive","identity","views","review"]:
            path=Path(temp)/stage
            subprocess.run([sys.executable,"-B","-X","utf8",str(D/(stage+".py")),str(path)],
                           cwd=D.parent,check=True,stdout=subprocess.DEVNULL)
            current={p.name:sha(p) for p in path.iterdir()}
            stored={p.name:sha(p) for p in (D/stage).iterdir()}
            if current!=stored:
                raise ValueError([k for k in current.keys() | stored.keys() if current.get(k)!=stored.get(k)])
            print("Matched",stage,len(current),flush=True)

if __name__=="__main__":run()
