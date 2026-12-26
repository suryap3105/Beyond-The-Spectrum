"""Shared, logged execution and fixed historical data locations."""
import csv, datetime as dt, json, os, subprocess, sys, time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["MPLCONFIGDIR"] = str(ROOT/".cache/mpl")
REPO = ROOT.parents[2] if ROOT.parent.name=="tmp" and ROOT.parent.parent.name=="runs" else ROOT
P = REPO.parent
ARCH = P/"v10_n7_baseline"
OLD = P/"observation_aware_v07_4/results"
PREV = P/"observation_aware_v07_3/results"
N6 = P/"v10_n6_review/runs/2086c4d6835645e78ff9c12e5cdc126b"
OUT = ROOT/"results"
CFG = json.loads((ROOT/"configs/base.json").read_text())
SEED = CFG["seed"]
REP = CFG["resamples"]
def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
def git(*args):
    return subprocess.check_output(["git","-C",str(REPO),*args],encoding="utf8").strip()
@contextmanager
def run(phase, task, config="configs/base.json"):
    if str(phase)=="3" and (REPO/"data/processed/FINAL_TEST_IDS.txt").exists():
        raise RuntimeError("Pre-lock phase is sealed")
    timestamp, start, status = now(), time.monotonic(), "ok"
    revision = git("rev-parse","HEAD")
    try:
        yield
    except BaseException as error:
        status = type(error).__name__+" "+str(error)[:160]
        raise
    finally:
        with open("runs/RUNLOG.csv","a",encoding="utf8",newline="") as f:
            csv.writer(f,lineterminator="\n").writerow([timestamp,revision,phase,task,config,SEED,
                round(time.monotonic()-start,3),status])
def save(df,name,index=False):
    df.to_csv(OUT/name,index=index,lineterminator="\n",float_format="%.15g")
def md(df):
    return "\n".join("| "+" | ".join(str(x).replace("|","/") for x in r)+" |"
        for r in [df.columns,["---"]*len(df.columns),*df.itertuples(index=False,name=None)])
def write(path,body):
    Path(path).write_text(body.strip()+"\n",encoding="utf8",newline="\n")
def registered(path):
    assert git("log","-1","--format=%H","--",path)
    assert not git("status","--porcelain","--",path)
