"""Pre-outcome statistical prototype. No enrollment, model loading or approval path."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/"protocol.json").read_bytes())
LIMIT=32/1410
POSITIVES=list(P["positive_minima"])
UNKNOWN={"","unknown","unresolved","none","nan","null","na","n/a","-","?"}
if not __debug__:raise RuntimeError("Assertions required")


def require(ok,reason):
    if not ok:raise ValueError(reason)


def bound(x,n,b,tail,upper):
    """Invert exp[-(n/b) KL(x || p)]. Retain the outward endpoint."""
    require(0<=x<=1 and n>=1 and 1<=b<=n and 0<tail<.5,"Invalid bound inputs")
    inside,outside=float(x),float(upper)
    threshold=-np.log(tail)*b/n
    for _ in range(66):
        p=(inside+outside)/2
        if rel_entr(x,p)+rel_entr(1-x,1-p)>=threshold:outside=p
        else:inside=p
    return outside


def sizes(host):
    """One adversarial unknown can attach to the largest resolved host."""
    counts=host[host.ne("")].value_counts()
    largest=int(counts.max()) if len(counts) else 0
    u=int(host.eq("").sum())
    return len(host)-u,u,largest+u


def envelope(value,n,u,b,tail,upper):
    # Unknown truth-class members contribute worst-case outcomes to each endpoint.
    if n==0:return float(upper)
    endpoint=bound(value/n,n,min(n,b),tail,upper)
    return (n*endpoint+u*int(upper))/(n+u)


def plan(known,unknown,largest):
    """No score inputs. Determine rank using host counts only."""
    require(known>=0 and unknown>=0 and ((known==0 and largest==0) or 1<=largest<=known),"Invalid host counts")
    total=known+unknown
    b=largest+unknown
    base=min(known,(total+1)//100)
    info=dict(n=total,known=known,unknown=unknown,b=b,nominal_rank=base,rank=0,upper=1.0)
    if total<P["calibration_negatives"] or not known:return info
    # A union bound protects both arms. Never use the observed number of ties to move the rank.
    def upper(rank):
        return envelope(rank-1,known,unknown,b,P["calibration_error"]/2,True)
    low,high=0,base
    while low<high:
        k=(low+high+1)//2
        if upper(k)<=LIMIT:low=k
        else:high=k-1
    info.update(rank=low,upper=upper(max(1,low)))
    return info


def validate(d):
    require({"parent","host","host_verified","regime","subtype","H","B"}<=set(d),"Missing input fields")
    x=d.copy().reset_index(drop=True)
    for k in ("parent","regime","subtype"):
        require(x[k].map(lambda v:isinstance(v,str) and bool(v.strip())).all(),"Missing "+k)
        x[k]=x[k].str.strip()
    x.parent=x.parent.str.casefold()
    require(x.parent.is_unique,"Repeated parent")
    require(x.regime.nunique()==1 and x.regime.iloc[0].lower() not in UNKNOWN,"Separate survey regimes required")
    require(x.subtype.isin(POSITIVES+P["negative_types"]).all(),"Unreviewed or ambiguous subtype")
    require(x.host_verified.map(lambda a:type(a) in (bool,np.bool_)).all(),"Explicit review state required")
    x.host=x.host.fillna("").astype(str).str.strip().str.casefold()
    require(not (x.host_verified & x.host.isin(UNKNOWN)).any(),"Missing resolved host")
    x.loc[~x.host_verified,"host"]=""
    x["positive"]=x.subtype.isin(POSITIVES)
    for k in ("H","B"):
        require(pd.api.types.is_numeric_dtype(x[k]) and np.isfinite(x[k]).all(),"Nonfinite score")
    return x


def calibrate(frame):
    d=validate(frame)
    require(d.positive.sum()>=P["calibration_Ibc"],"Missing calibration positive")
    neg=d[~d.positive]
    n,u,b=sizes(neg.host)
    record=plan(n,u,b-u)
    if not record["rank"]:return record
    resolved=neg[neg.host.ne("")]
    for arm in P["arms"]:
        scores=resolved[arm].to_numpy(dtype=float)
        cut=float(np.partition(scores,-record["rank"])[-record["rank"]])
        record[arm]=dict(cut=cut,strict_above_known=int((scores>cut).sum()),
                         strict_above_all=int((neg[arm]>cut).sum()),ties=int((scores==cut).sum()))
    return record


def probability(mask,host,upper):
    n,u,b=sizes(host)
    require(mask.index.equals(host.index) and len(host)>0,"Mismatched denominators")
    return envelope(int(mask[host.ne("")].sum()),n,u,b,P["qualification_error"]/8,upper)


def paired(d):
    # Simultaneous intervals for the two discordant event probabilities.
    gain=d.b & ~d.h
    loss=d.h & ~d.b
    lower=probability(gain,d.host,False)-probability(loss,d.host,True)
    return dict(n=len(d),gain=int(gain.sum()),loss=int(loss.sum()),delta=(gain.sum()-loss.sum())/len(d),
                lower=lower,unknown=sizes(d.host)[1],max_block=sizes(d.host)[2])


def precision(t,f):
    prior=P["prior"]
    den=prior*t+(1-prior)*f
    return prior*t/den if den else None


def evaluate(cal,qual):
    a,q=validate(cal),validate(qual)
    require(a.regime.iloc[0]==q.regime.iloc[0],"Incompatible survey designs")
    require(not set(a.parent)&set(q.parent),"Overlapping parents")
    require(not ((set(a.host)&set(q.host))-{""}),"Shared resolved calibration and evaluation hosts")
    cut=calibrate(a)
    result=dict(status="INCOMPLETE",calibration=cut,registration=False,approval=False,promotion=False)
    if not cut["rank"]:return result
    q["h"]=q.H>cut["H"]["cut"]
    q["b"]=q.B>cut["B"]["cut"]
    pos,neg=q[q.positive],q[~q.positive]
    ordinary=pos[pos.subtype.isin(["Ib","Ic"])]
    audit={}
    for label in POSITIVES+P["negative_types"]:
        s=q[q.subtype.eq(label)]
        audit[label]=dict(parents=len(s),H=int(s.h.sum()),B=int(s.b.sum()),
                          gains=int((s.b & ~s.h).sum()),losses=int((s.h & ~s.b).sum()))
    result["subtypes"]=audit
    if not len(ordinary) or not len(neg):return result
    t=[probability(pos.b,pos.host,upper) for upper in (False,True)]
    f=[probability(neg.b,neg.host,upper) for upper in (False,True)]
    ppv=[precision(t[0],f[1]),precision(t[1],f[0])]
    overall,pool=paired(pos),paired(ordinary)
    auc={k:roc_auc_score(q.positive,q[k],max_fpr=LIMIT) for k in ("H","B")}
    checks=dict(point_budget=int(neg.b.sum())<=len(neg)*32//1410,upper_fpr=f[1]<=LIMIT,
                precision=ppv[0] is not None and ppv[0]>=P["min_precision"],
                no_loss=overall["loss"]==0,overall_pair=overall["lower"]>0,
                ordinary_pair=pool["lower"]>0,margin=overall["delta"]>=P["min_gain"],
                both_ordinary=all(audit[k]["gains"]>=1 for k in ["Ib","Ic"]),
                branch_consistency=all(audit[k]["B"]>=audit[k]["H"] for k in POSITIVES),
                partial_auc=auc["B"]>auc["H"])
    eligible=(len(pos)>=P["minimum_positives"] and len(neg)>=P["minimum_negatives"]
        and all(audit[k]["parents"]>=v for k,v in P["positive_minima"].items())
        and all(audit[k]["parents"] for k in P["negative_types"]))
    result.update(status=("INCOMPLETE" if not eligible else "DESIGN_CRITERIA_MET" if all(checks.values()) else "FAIL"),
           positives=len(pos),negatives=len(neg),TP=int(pos.b.sum()),FP=int(neg.b.sum()),
           TP_H=int(pos.h.sum()),FP_H=int(neg.h.sum()),negative_block=sizes(neg.host)[2],
           unknown_negatives=sizes(neg.host)[1],sensitivity=t,FPR=f,standardized_precision=ppv,
           overall=overall,ordinary=pool,partial_auc=auc,checks={k:bool(v) for k,v in checks.items()})
    return result
