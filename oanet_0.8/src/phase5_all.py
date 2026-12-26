"""Regenerate all development baselines, never the sealed set."""
from approved import *
approved()
with run(5,"complete",PLAN):
    for script,args in [("frozen_dev",[]),("photometry",[]),("learning",["villar","prior","logit"]),
                        ("literature",[]),("evaluation",[])]:
        subprocess.run([sys.executable,"-B","-X","utf8","src/"+script+".py",*args],check=True)
