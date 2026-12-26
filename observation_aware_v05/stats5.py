"""Precommitted paired calibration contrasts. No real predictions or model access."""
from pathlib import Path
import sys, hashlib, math, os, json
from functools import lru_cache
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[name]="1"
import numpy as np
import pandas as pd
from scipy.stats import binom, beta
from scipy.special import ndtri, ndtr
D=Path(__file__).resolve().parent
Q=D.parent/"v10_n8_qualification_102"
sys.path.insert(0,str(Q))
import design as v
from sklearn.metrics import roc_auc_score

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    assert sha(D/"PLAN.md")=="e57b174acdfa1195587cb9d26955da36b884d5f287b3da96ecaeec76ab80662f"
    assert sha(Q/"manifest.json")=="a57ec24c57146d529dbf64f8fb355ac1069320667c6505386a2ac00ef2048d1a"
    assert all(sha(Q/k)==s for k,s in json.loads((Q/"manifest.json").read_bytes()).items())
    assert list(v.P["positive_minima"].values())==[30,30,15,10,15]
    assert not (v.P["approval"] or v.P["selected_alternative"])
if not __debug__:raise RuntimeError("Enable assertions")
N=200
A=v.P["calibration_error"]/2
CEIL=v.LIMIT
METHODS=["iid_diagnostic","size_vector","v102_worst"]
SCENARIOS=["singleton","historical_sizes","unequal","ten","split_some","split_all","merge",
           "unknown","survey_linkage","window_seen","window_hidden","window_unknown",
           "survey_drift","cadence_drift","ties","null"]
def write(out,name,data):
    frame=pd.DataFrame(data)
    assert not (out/name).exists()
    if name.endswith(".gz"):
        import gzip
        (out/name).write_bytes(gzip.compress(frame.to_csv(index=False,float_format="%.14g",lineterminator="\n").encode(),mtime=0))
    else:frame.to_csv(out/name,index=False,float_format="%.14g",lineterminator="\n")

def groups(n,pattern):
    sizes=np.resize(pattern,n)
    return np.repeat(np.arange(n),sizes)[:n]
def hist(h):
    counts=np.bincount(h)
    return tuple((int(b),int(np.sum(counts==b))) for b in np.unique(counts) if b)
@lru_cache(None)
def layout(n,s):
    ids=np.arange(n)
    truth=ids
    if s=="historical_sizes":
        sizes=np.random.default_rng([5017,n,50]).choice([1,2,4],size=n,p=np.array([8880,62,1])/8943)
        truth=np.repeat(ids,sizes)[:n]
    if s in ("unequal","split_some","survey_linkage","unknown"):truth=groups(n,[1,1,1,2,1,1,1,4,1,1,1,1,1,10])
    if s in ("ten","split_all"):truth=ids//10
    seen=truth.copy()
    if s=="merge":seen=ids//10
    if s=="split_all":seen=ids
    if s=="split_some":seen=np.where(truth%14==13,ids+n,truth)
    if s=="survey_linkage":seen=np.where(ids>=n//2,ids+n,truth)
    unresolved=np.zeros(n,dtype=bool)
    if s=="unknown":unresolved[::500]=True
    if s=="survey_linkage":unresolved[n//2::250]=True
    return truth,seen,unresolved

def size_rank(blocks):
    # For each lambda < 0 the log MGF bounds the CDF at k-1. Freeze k before seeing scores.
    n=sum(b*m for b,m in blocks)
    if n<1500:return 0
    lam=-np.geomspace(1.e-5,64,4096)
    log_mgf=sum(m*np.log1p(CEIL*np.expm1(b*lam)) for b,m in blocks)
    max_x=np.max((log_mgf-np.log(A))/lam)
    return min((n+1)//100,max(0,1+math.floor(max_x-1e-10)))

@lru_cache(None)
def rank(n,s,method):
    if s in ("window_seen","window_unknown"):return 0
    if method==METHODS[0]:return v.plan(n,0,1)["rank"]
    _,h,u=layout(n,s)
    blocks=hist(h[~u])
    if method==METHODS[1]:return 0 if u.any() else size_rank(blocks)
    assert method==METHODS[2]
    return int(v.plan(int((~u).sum()),int(u.sum()),max(b for b,m in blocks))["rank"])

def exact_failure(blocks,k,p):
    # Independent Bernoulli hosts at threshold. Event counts are multiples of the host sizes.
    if k<1:return None
    pmf=np.ones(1)
    for b,m in blocks:
        count=np.arange(min(m,(k-1)//b)+1)
        prob=np.zeros(int(count[-1])*b+1)
        prob[b*count]=binom.pmf(count,m,p)
        pmf=np.convolve(pmf,prob)[:k]
    return float(pmf.sum())

def planrow(n,s,method):
    t,h,u=layout(n,s)
    keep=np.ones(n,bool) if method==METHODS[0] else ~u
    blocks=hist(t[keep])
    k=rank(n,s,method)
    # At ceiling, allow each excluded future outcome to exceed the cut.
    p=max(0.,(n*CEIL-(~keep).sum())/keep.sum())
    applicable=s not in ("survey_drift","cadence_drift","ties","window_hidden")
    tail=exact_failure(blocks,k,p) if applicable else None
    return dict(scenario=s,n=n,method=method,rank=k,true_sizes=str(hist(t)),
                declared_sizes=str(hist(h[~u])),unresolved=u.sum(),perfect_block_tail=tail,
                violates_budget=None if tail is None else tail>A)

@lru_cache(None)
def endpoint(k,n,upper):
    return v.envelope(int(k),int(n),0,1,v.P["qualification_error"]/8,upper)
def gate(tp,hp,fp,cats,auc_ok):
    # All evaluation hosts are internally distinct in this contrast. Cross-window errors are separate.
    n=len(tp);m=len(fp);o=cats<2
    def lower(t,h):
        return endpoint((t&~h).sum(),len(t),False)-endpoint((h&~t).sum(),len(t),True)
    f=endpoint(fp.sum(),m,True)
    precision=v.precision(endpoint(tp.sum(),n,False),f)
    branch=np.bincount(cats,weights=tp.astype(int)-hp.astype(int),minlength=5)
    checks=(fp.sum()<=m*32//1410,f<=CEIL,precision is not None and precision>=v.P["min_precision"],
        not (hp&~tp).any(),lower(tp,hp)>0,lower(tp[o],hp[o])>0,
        (tp.sum()-hp.sum())/n>=v.P["min_gain"],all((tp&~hp&(cats==i)).any() for i in (0,1)),
        all(branch>=0),auc_ok)
    return checks

def draw(i,n,s,verify=False):
    r=lambda j:np.random.default_rng([5017,n,i,j])
    truth,observed,u=layout(n,s)
    nn=2200;np_=180
    def paired(raw,rho):
        raw[:,1]=rho*raw[:,0]+math.sqrt(1-rho**2)*raw[:,1]
        return raw
    common=r(1).standard_normal((n,2))
    c=paired(np.sqrt(.65)*common[truth]+np.sqrt(.35)*r(2).standard_normal((n,2)),.92)
    test=r(3).standard_normal((nn,2))
    if s in ("window_seen","window_hidden","window_unknown"):
        test[:500]=np.sqrt(.65)*common[:500]+np.sqrt(.35)*test[:500]
    test=paired(test,.92)
    tags=r(4).choice(7,nn,p=[.57,.03,.04,.22,.04,.07,.03])
    cats=r(5).choice(5,np_,p=[.30,.30,.15,.10,.15])
    pos=paired(r(6).standard_normal((np_,2)),.95)
    pos+=ndtri([.18,.18 if s=="null" else .70])-ndtri(CEIL)
    pos+=np.array([-.12,-.12,.28,.08,.02])[cats,None]
    if s=="survey_drift":test[:,1]+=.25
    if s=="cadence_drift":test[:,1]+=np.where(tags>=2,.35,.1)
    if s=="ties":c,test,pos=[np.round(x*2)/2 for x in (c,test,pos)]
    g0=r(7).lognormal(np.log(2.5),.3,n)
    g1=r(8).lognormal(np.log(1 if s=="cadence_drift" else 2.5),.3,nn)
    x,y=c[:,1],test[:,1]
    xx,yy=np.sort(x),np.sort(y)
    pts=np.concatenate((xx,yy))
    ks=np.abs(np.searchsorted(xx,pts,side="right")/n-np.searchsorted(yy,pts,side="right")/nn).max()
    alarm=ks>.08 or abs(np.quantile(x,.99)-np.quantile(y,.99))>.35 or not .75<=np.median(g1)/np.median(g0)<=4/3
    score=np.vstack((pos,test))
    auc=[roc_auc_score(np.arange(len(score))<np_,z,max_fpr=CEIL) for z in score.T]
    floor=all(np.bincount(cats,minlength=5)>=list(v.P["positive_minima"].values())) and len(set(tags))==7
    rows=[]
    for method in METHODS:
        k=rank(n,s,method)
        rec=dict(n=n,scenario=s,trial=i,method=method,rank=k,drift=bool(alarm),floors=bool(floor),status="INCOMPLETE")
        if k:
            known=c if method==METHODS[0] else c[~u]
            cut=np.partition(known,-k,axis=0)[-k]
            hp,tp=(pos>cut).T
            fp=test[:,1]>cut[1]
            checks=gate(tp,hp,fp,cats,auc[1]>auc[0])
            p=ndtr(-cut)
            if s=="survey_drift":p[1]=ndtr(.25-cut[1])
            if s=="cadence_drift":p[1]=.4*ndtr(.35-cut[1])+.6*ndtr(.1-cut[1])
            if s=="ties":p=ndtr(-cut-.25)
            rec.update(cut_H=cut[0],cut_B=cut[1],true_H=p[0],true_B=p[1],over_B=bool(p[1]>CEIL),
                       over_either=bool(max(p)>CEIL),miss_FPR=bool(p[1]>endpoint(fp.sum(),nn,True)),
                       fp=fp.sum(),tp=tp.sum(),checks="".join(str(int(a)) for a in checks),
                       status=("INCOMPLETE" if not floor else "DESIGN_CRITERIA_MET" if all(checks) else "FAIL"))
        rows.append(rec)
    if verify and s not in ("window_seen","window_unknown"):
        a=pd.DataFrame(dict(parent=["a"+str(j) for j in range(n+1)],host=["a"+str(j) for j in [*observed,n*3]],
              subtype=["normal"]*n+["Ib"],host_verified=np.r_[~u,True],regime="one",H=np.r_[c[:,0],0],B=np.r_[c[:,1],0]))
        testid=["b"+str(j) for j in range(nn+np_)]
        b=pd.DataFrame(dict(parent=testid,host=testid,host_verified=True,regime="one",
                subtype=np.r_[np.array(v.POSITIVES)[cats],np.array(v.P["negative_types"])[tags]],H=score[:,0],B=score[:,1]))
        ref=v.evaluate(a,b)
        assert ref["status"]==rows[-1]["status"] and ref["calibration"]["rank"]==rows[-1]["rank"]
        if rows[-1]["rank"]:
            assert ref["calibration"]["B"]["cut"]==rows[-1]["cut_B"]
            assert "".join(str(int(ok)) for ok in ref["checks"].values())==rows[-1]["checks"]
            assert (ref["FP"],ref["TP"])==(rows[-1]["fp"],rows[-1]["tp"])
    return rows

def summarize(trials):
    rows=[]
    for (s,n,m),g in trials.groupby(["scenario","n","method"],sort=False):
        ok=g.status.eq("DESIGN_CRITERIA_MET");k=int(ok.sum())
        t=g[g["rank"]>0]
        k2=int(t.over_B.sum()) if len(t) else 0
        rows.append(dict(scenario=s,n=n,method=m,trials=len(g),rank=g["rank"].iloc[0],
           calibrated=len(t),incomplete=g.status.eq("INCOMPLETE").sum(),failed=g.status.eq("FAIL").sum(),met=k,
           joint=k/len(g),mc_low=beta.ppf(.025,k,len(g)-k+1) if k else 0,
           mc_high=beta.ppf(.975,k+1,len(g)-k) if k<len(g) else 1,
           b_overruns=k2 if len(t) else None,b_coverage=1-k2/len(t) if len(t) else None,
           either_overruns=t.over_either.sum() if len(t) else None,
           fpr_misses=t.miss_FPR.sum() if len(t) else None,drift=g.drift.sum(),flagged_pass=(ok&g.drift).sum()))
    return rows

def recruitment(out):
    data=pd.read_csv(D.parent/"observation_aware_v02/public/bts_quality.csv")
    assert data.ZTFID.is_unique and (data.peakt+57999.5<61375).all()
    year=pd.to_datetime(data.peakt+57999.5,unit="D",origin="1858-11-17").dt.year
    mapping={"SN Ib":"Ib","SN Ic":"Ic","SN Ic-BL":"Ic_BL","SN Ibn":"Ibn","SN Ib/c":"Ibc_unspecified",
             "SN Ia":"normal","SN Ia-91bg":"91bg","SN Ia-pec":"peculiar_Ia","SN II":"normal_II",
             "SN IIb":"IIb","SN IIn":"IIn","SN II-pec":"other_CC"}
    data=data.assign(year=year,group=data.type.map(mapping))
    data=data[(data.peakmag<18.5)&(data.year.between(2019,2025))]
    cols=v.POSITIVES+v.P["negative_types"]
    yearly=pd.crosstab(data.year,data.group).reindex(columns=cols,fill_value=0)
    assert yearly.iloc[:,:5].sum().tolist()==[62,88,49,26,7]
    write(out,"yearly.csv",yearly.reset_index())
    samples=yearly.to_numpy()[np.random.default_rng(5017).integers(0,7,(20000,31))]
    result=[]
    for years in (1,3,5,7,10,15,20,30):
        cal=samples[:,0,:]
        q=samples[:,1:years+1,:].sum(axis=1)
        ok=q[:,:5]>=list(v.P["positive_minima"].values())
        controls=(q[:,5:].sum(axis=1)>=2200)&(q[:,5:]>=1).all(axis=1)
        valid_cal=(cal[:,5:].sum(axis=1)>=1500)&(cal[:,:5].sum(axis=1)>=1)
        result.append(dict(evaluation_years=years,p_cal_one_year=valid_cal.mean(),p_control=controls.mean(),
                 p_all_positive=ok.all(axis=1).mean(),p_all_eval=(ok.all(axis=1)&controls).mean(),
                 **{"p_"+x:y for x,y in zip(v.POSITIVES,ok.mean(axis=0))}))
    write(out,"recruitment.csv",result)
    # Count separate historical-year draws for a dedicated calibration period.
    rows=[]
    for years in (1,2,3,4,5,7,10):
        cal=samples[:,:years,:].sum(axis=1)
        for n in (1500,3000):
            rows.append(dict(calibration_years=years,negatives=n,
                p_counts=((cal[:,5:].sum(axis=1)>=n)&(cal[:,:5].sum(axis=1)>=1)).mean()))
    write(out,"accrual.csv",rows)

def run(out):
    check()
    out.mkdir()
    recruitment(out)
    plans=[planrow(n,s,m) for n in (1500,2000,3000,4500,6000,9000,12000) for s in SCENARIOS for m in METHODS]
    write(out,"ranks.csv",plans)
    rows=[]
    for n in (1500,3000):
        for s in SCENARIOS:
            for i in range(N):rows.extend(draw(i,n,s,i==0))
            print(n,s,len(rows),flush=True)
    trials=pd.DataFrame(rows)
    write(out,"trials.csv.gz",trials)
    write(out,"summary.csv",summarize(trials))
if __name__=="__main__":run(Path(sys.argv[1]) if len(sys.argv)>1 else D/"statistics")

