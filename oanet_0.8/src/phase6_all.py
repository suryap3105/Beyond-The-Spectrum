"""Reproduce the fixed sequence on development. Never select or retune on final results."""
from approved import *
approved()
if (ROOT/"preregistration/final_model.sha256").exists():
    raise RuntimeError("Artifact already frozen. Use a clean development replay directory.")
with run(6,"complete",PLAN):
    for script,args in [("ladder",["1"]),("augment",[]),("ladder",["2"]),("ladder",["3"]),
                        ("ladder",["4"]),("ladder",["5"]),("finalize",[])]:
        subprocess.run([sys.executable,"-B","-X","utf8","src/"+script+".py",*args],check=True)
