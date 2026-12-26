"""Cached, offline phase 3 reproduction, available before the test lock only."""
from common import *
if (ROOT/"data/processed/FINAL_TEST_IDS.txt").exists():
    raise RuntimeError("Pre-lock reproduction would read the complete dataset")
with run(3,"offline"):
    for args in (("fetch","1"),("fetch","2"),("recover","local"),("recover",),("dataset",),("validate_data",),("exposure",)):
        subprocess.run([sys.executable,"-B","src/"+args[0]+".py",*args[1:]],check=True)
