"""R0 uses positive allowlists. No import or call to an evaluation entry point."""
from pathlib import Path
import hashlib, json, subprocess, os, sys, datetime as dt, time
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[key]="1"
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/"src"))
import pandas as pd
import numpy as np
from metrics import wilson, newcombe
from protocol import weights, before
from contextlib import contextmanager

CONFIG=Path("configs/R0_diagnostics.json")
HASH="4a79deabd1c8195193ac8d3c3dbac3bef55f9226f5cd4c0b6f47bb5d4fd4e22e"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if sha(CONFIG)!=HASH:raise ValueError("R0 configuration changed")
C=json.loads(CONFIG.read_text())
I=C["inputs"]
B=C["baseline"]
def git(*args):return subprocess.check_output(["git",*args],encoding="utf8").strip()
def utc():return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
def require(ok,message):
    if not ok:raise ValueError(message)
def save(out,name,records):
    tab=records if isinstance(records,pd.DataFrame) else pd.DataFrame(records)
    tab.to_csv(out/(name+".csv"),index=False,float_format="%.17g",lineterminator="\n")
def read(out,name):return pd.read_csv(out/(name+".csv"),float_precision="round_trip")
def write(path,text):path.write_text(text.strip()+"\n",encoding="utf8",newline="\n")
def md(t):
    return "\n".join("| "+" | ".join(str(v).replace("|","/") for v in row)+" |"
        for row in [t.columns,["---"]*len(t.columns),*t.itertuples(index=False,name=None)])
def rate(x,n):
    if n==0:return "undefined"
    l,h=wilson(int(x),int(n))
    return f"{int(x)}/{int(n)} · {x/n:.1%} [{l:.1%}, {h:.1%}]"
def ci(value,lo,hi,dec=4):
    if not np.isfinite([value,lo,hi]).all():return "undefined or unsupported"
    return f"{value:.{dec}f} [{lo:.{dec}f}, {hi:.{dec}f}]"
def interval(z):
    x=z[1:]; x=x[np.isfinite(x)]
    lo,hi=np.quantile(x,[.025,.975]) if len(x)>=C["minimum_valid"] and np.isfinite(z[0]) else (np.nan,np.nan)
    return dict(value=z[0],low=lo,high=hi,valid=len(x),summary=ci(z[0],lo,hi))
@contextmanager
def logged(out,stage):
    stamp=utc(); t=time.monotonic(); status="ok"
    try:yield
    except BaseException as e:
        status=repr(e)[:300]; raise
    finally:
        row=dict(utc=stamp,commit=git("rev-parse","HEAD"),task=stage,config=CONFIG.as_posix(),sha256=HASH,
            seed=C["seed"],seconds=round(time.monotonic()-t,3),status=status)
        with (out/"RUNLOG.jsonl").open("a",encoding="utf8",newline="\n") as h:h.write(json.dumps(row)+"\n")

def inventory(out):
    require(git("rev-parse","8ca7ff2:"+str(CONFIG.as_posix()))==git("hash-object",CONFIG.as_posix()),"Config registration")
    require(git("rev-parse","8ca7ff2:"+C["plan"])==git("hash-object",C["plan"]),"Amendment changed")
    cfg=json.loads(Path(I["candidate"]).read_text())
    require(sha(I["candidate"])==C["candidate_sha256"],"Archived candidate mismatch")
    receipt=json.loads(Path(I["receipt"]).read_text())
    require(receipt["development_sha256"]==C["development_sha256"],"Development digest")
    members=set(I.values())|{"configs/base.json","configs/final_model.json","preregistration/PREREG_0.8_G4_v2.md"}
    members.update("src/"+k+".py" for k in ("metrics","protocol","dataset","exposure","lock","learning","photometry","villar","recall_policy","ladder","augment","evaluation"))
    members.update("results/tuning_"+k+".csv" for k in ("prior","logit","villar","fixed_phase","dropout","two_stage"))
    for tag in ("final","baseline"):members.update(cfg[tag]["artifacts"])
    expected={I[name]:C[name+"_sha256"] for name in ("development","features")}
    # A single git process reads only explicitly named, pre-existing development files.
    tracked=sorted(members-set(expected))
    items=("\n".join(B+":"+x for x in tracked)+"\n").encode()
    import io
    pipe=io.BytesIO(subprocess.check_output(["git","cat-file","--batch"],input=items))
    for filename in tracked:
        _,typ,size=pipe.readline().split()
        require(typ==b"blob","Expected blob "+filename)
        expected[filename]=hashlib.sha256(pipe.read(int(size))).hexdigest()
        require(pipe.read(1)==b"\n","Git stream")
    rows=[]
    for f in sorted(members):
        digest=sha(f)
        require(digest==expected[f],"Input mismatch "+f)
        rows.append(dict(path=f,sha256=digest,checked_against="R0 pin" if f.startswith("data/") else B))
    save(out,"inputs",rows)
    return cfg

def cohort():
    keys=["oid","peak_year","family","type","source","model_screen","near_record","strict_exact",
        "registry_screen","identity_registry","v07_registry","tns_match","unmatched_exact"]
    raw=pd.read_parquet(I["development"],columns=["parent","band","mjd",*keys])
    group=raw.groupby("parent")
    require(raw.peak_year.le(2023).all() and raw.tns_match.all() and not raw[keys].isna().any().any(),"Development bounds")
    require(group[keys].nunique().eq(1).all().all(),"Metadata inconsistent")
    t=group[keys].first().sort_index()
    t["last"]=group.mjd.max()
    t["y"]=t.family.eq("Ibc").astype(int)
    require(t.oid.is_unique and t.type.isin(["SN Ib","SN Ic","SN Ic-BL","SN Ib/c"]).eq(t.y).all(),"Labels or identity")
    require(t.unmatched_exact.eq(t.tns_match&~t.model_screen&~t.near_record).all(),"Screen inconsistent")
    require(t.strict_exact.eq(t.unmatched_exact&~t.registry_screen).all(),"Wrong registry logic")
    x=pd.read_parquet(I["features"]).sort_index()
    pd.testing.assert_index_equal(t.index,x.index)
    for name in ("g_status","r_status"):t[name]=x[name]
    for i,b in enumerate("gr"):
        n=raw[raw.band.eq(i)].groupby("parent").mjd.nunique().reindex(t.index,fill_value=0)
        require((n<7).eq(t[b+"_status"].eq("few_epochs")).all(),"Epoch rule")
    t["bands"]=t[["g_status","r_status"]].eq("ok").sum(axis=1).astype(int)
    t["support"]=np.take(C["groups"],t.bands)
    t["fold"]=t.peak_year
    def cached(name):
        return pd.read_csv(I[name],float_precision="round_trip").set_index("parent",verify_integrity=True).sort_index()
    s=cached("predictions")
    paired=t[t.fold.ge(2019)]
    pd.testing.assert_frame_equal(paired[s.columns.intersection(t.columns)],s[s.columns.intersection(t.columns)],check_dtype=False,check_exact=True)
    for key,col,k in [("augmented","final_raw","raw"),("reference","baseline_raw","raw"),("calibration","final_prob","platt")]:
        a=cached(key)
        pd.testing.assert_series_equal(a[k],s[col],check_names=False,check_exact=True)
        require(a.fold.eq(s.fold).all() and a.y.eq(s.y).all(),"Wrong cached folds")
    t=t.join(s[["final_raw","baseline_raw","final_prob","final_new"]],validate="one_to_one")
    require(set(t.fold)=={2018,2019,*C["years"]},"Unexpected years")
    return t,x

def views(t):
    dev=t[t.fold.isin(C["years"])]
    yield "primary_2020_23",dev
    yield "matched_2020_23",dev[dev.unmatched_exact]
    for year,g in t[t.fold.ge(2019)].groupby("fold"):
        yield str(year),g
        if year in C["years"]:yield "matched_"+str(year),g[g.unmatched_exact]
