"""No learning. Repeat frozen scoring on masked observations in a single quarantined partition."""
import os
for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[key]="1"
from screen import *
from bank import profile
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(OLD))
import network as prototype
sys.path.insert(0,str(Q))
import rotations as rot
import seal

VIEWS=["original","matched","no_early","no_late","noisy","r_only"]


def match(v,template):
    delta=abs(v.day.to_numpy()[:,None]-template.day.to_numpy()[None,:])
    allowed=(delta<=1.5)&(v.band.to_numpy()[:,None]==template.band.to_numpy()[None,:])
    row,col=linear_sum_assignment(np.where(allowed,delta,1.e6))
    i=allowed[row,col]
    z=v.iloc[row[i]].copy()
    z["donor_pid"]=template.pid.iloc[col[i]].values
    z["lag"]=delta[row[i],col[i]]
    return z


def degraded(v,template):
    span=v.day.max()
    low=v.copy()
    noise=np.random.default_rng(int(sha_value(v.oid.iloc[0])[:12],16))
    low["flux"]+=noise.normal(size=len(low))*np.sqrt(3)*low.sigma
    low["sigma"]*=2
    return [v.copy(),match(v,template),v[v.day>=span/3].copy(),v[v.day<=2*span/3].copy(),
            low.loc[low.flux>=3*low.sigma].copy(),v.loc[v.band=="r"].copy()]


def sha_value(name):return hashlib.sha256(("paired-v02-"+name).encode()).hexdigest()


def fit_support(v,key):
    if v.empty:return {}
    measured=np.c_[v.day,v.band.eq("r").astype(int),v.flux,v.sigma,np.ones(len(v)),np.zeros(len(v))]
    draws,ok=prototype.posterior(measured,int(sha_value(key)[:12],16))
    return dict(approx_fit_ok=ok,rise_sd_days=draws[:,2].std(),plateau_sd_days=draws[:,3].std(),
                decline_sd_days=draws[:,5].std(),colour_logratio_sd=draws[:,6].std() if profile(v)["pairs"] else np.nan)


def prepare():
    c=pd.read_csv(D/"bank/bts_candidates.csv",usecols=["oid","nights","span","phase_support","bands","partition"])
    assert c.partition.eq("quarantine").all()
    v=pd.read_csv(D/"bank/ztf_visits.csv",dtype={"pid":str},float_precision="round_trip")
    assert v.mjd.lt(STOP).all() and v.in_window.all()
    dust=pd.read_csv(RAW/"bts_history.csv",usecols=["ZTFID","A_V"],index_col="ZTFID")
    donor=c[(c.nights<10)&c.bands.eq(2)].sort_values(["span","oid"],ascending=[False,True]).iloc[0].oid
    template=v[v.oid==donor]
    rows=[];members=[];curves={}
    for oid in sorted(c.oid[c.phase_support]):
        assert oid!=donor
        base=v[v.oid==oid]
        for view,vis in zip(VIEWS,degraded(base,template)):
            uid=oid+"_"+view
            row=dict(uid=uid,oid=oid,view=view,partition="quarantine",ebv=float(dust.at[oid,"A_V"])/3.1,
                     trigger=vis.mjd.min(),donor=donor if view=="matched" else "",
                     omitted=len(base)-len(vis),**profile(vis),**fit_support(vis,uid))
            rows.append(row)
            if len(vis):
                members.append(vis.assign(uid=uid,view=view))
                curves[uid]=np.c_[vis.mjd,vis.band.eq("r").astype(int),vis.flux,vis.sigma]
    return pd.DataFrame(rows),pd.concat(members,ignore_index=True),curves


def run(dest):
    release=seal.check()
    assert release=="76def5fe91c8682c0066977ed37a3c62c9326903d63bcf01be5949717c5266f3"
    meta,members,curves=prepare()
    supported=meta.loc[meta.uid.isin(curves)].set_index("uid")
    supported.index.name="oid"
    assert supported.ebv.between(0,1).all()
    dest.mkdir()
    save(dest/"support.csv",meta)
    save(dest/"membership.csv",members)
    dump(dest/"pre_score.json",dict(release=release,inputs={str(p.relative_to(D)):sha(p) for p in
      [D/"paired.py",D/"DESIGN.md",D/"bank/ztf_visits.csv",D/"bank/bts_candidates.csv",D/"bank.py",RAW/"bts_history.csv"]},
      membership=sha(dest/"membership.csv"),support=sha(dest/"support.csv"),shape_code=sha(OLD/"network.py")))
    rows=rot.generate(supported[["ebv","trigger"]],curves)
    mean,_=rot.aggregate(rows,supported.index,rot.recipe())
    save(dest/"rotations.csv",rows[["oid","rotation","A","B"]].rename(columns={"oid":"uid"}))
    limits=rot.load(Q/"archive/n8_snapshot.json")["original_cutoffs"]
    result=[]
    for arm in "AB":
        spread=rows.groupby("oid")[arm].std(ddof=1)
        for z in meta.itertuples():
            if z.uid not in mean.index:
                state="empty"
            elif mean.at[z.uid,"A"]==-12:
                state="unsupported"
            else:
                state="scored"
            t=limits[arm]["binding"]
            s=mean.at[z.uid,arm] if state=="scored" else np.nan
            result.append(dict(oid=z.oid,uid=z.uid,view=z.view,model="H" if arm=="A" else "B",state=state,
                               logit=s,rotation_sd=spread.get(z.uid) if state=="scored" else np.nan,
                               legacy_cut=t,legacy_call=int(s>t) if state=="scored" else np.nan))
    r=pd.DataFrame(result)
    ref=r[r.view.eq("original")][["oid","model","logit","legacy_call"]]
    r=r.merge(ref,on=["oid","model"],validate="many_to_one",suffixes=("","_ref"))
    r["absolute_drift"]=(r.logit-r.logit_ref).abs()
    r["call_switch"]=(r.legacy_call-r.legacy_call_ref).abs()
    save(dest/"stability.csv",r)
    summary=r.groupby(["model","view"]).agg(parents=("oid","size"),paired=("absolute_drift","count"),
           median_absolute_logit_change=("absolute_drift","median"),mean_absolute_logit_change=("absolute_drift","mean"),
           median_rotation_sd=("rotation_sd","median"),legacy_calls=("legacy_call","sum"),switches=("call_switch","sum"))
    save(dest/"summary.csv",summary.reset_index())
    print(summary.round(4).to_string())


if __name__=="__main__":run(Path(sys.argv[1]))
