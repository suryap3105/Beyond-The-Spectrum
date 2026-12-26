"""Version isolation and plain data I/O."""
import os,sys,json,gzip,hashlib,re,tarfile
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[k]="1"
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
P=D/"public"
R=D.parent
A=R/"observation_aware_v03"
B=R/"observation_aware_v02"
ONE=R/"observation_aware_v01"
Q=R/"v10_n8_qualification_102"
sys.path.insert(0,str(A))
from common import read_record,angle,values,sha,previous,jsonfile,check_archive,write
from identity import keys
from scipy.spatial import cKDTree
if not __debug__:raise RuntimeError("Assertions required")

def check():
    check_archive()
    for folder,pin in [(A,"9aea32f50467a55232ee47aff12d9b2988fe092ea619d4d4eed721ffc8d0ad6b"),
                       (Q,"a57ec24c57146d529dbf64f8fb355ac1069320667c6505386a2ac00ef2048d1a")]:
        assert sha(folder/"manifest.json")==pin==(folder/"RELEASE.sha256").read_text().strip()
        assert all(sha(folder/k)==v for k,v in jsonfile(folder/"manifest.json").items())
    for file,info in jsonfile(ONE/"intake/sdss_inputs.json").items():
        assert sha(ONE/"public"/file)==info["sha256"]

def read(f):
    return pd.read_csv(f,keep_default_na=False,low_memory=False)

def dump(f,obj):
    with f.open("x",encoding="utf8",newline="\n") as s:json.dump(obj,s,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False);s.write("\n")
