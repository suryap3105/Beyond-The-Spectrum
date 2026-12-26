"""Matched simulated operating characteristics, independent of development data."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import screen
sys.path.insert(0,str(screen.Q))
import power
from scipy.special import ndtri,betaincinv
from scipy.stats import poisson
import numpy as np
import pandas as pd

LIMIT=32/1410
K=1500
M=2200
N=180
TRIALS=3000
CLASS=["normal","91bg","peculiar_Ia","Iax","normal_II","IIb","IIn","other_CC"]
P0=[.57,.03,.03,.01,.22,.04,.07,.03]
P1=[.45,.04,.055,.025,.26,.045,.085,.04]
SCENARIOS=["common","heterogeneous","heavy_tail","harder_mix","survey_shift","cadence_shift","joint_shift"]


def negatives(rng,size):
    # Draw common noise before selecting a scenario so differences are paired.
    z=rng.standard_normal((size,2))
    z[...,1]=.92*z[...,0]+np.sqrt(1-.92**2)*z[...,1]
    return z,rng.random(size),rng.random(size),rng.random(size),rng.chisquare(5,size)


def shift(base,scenario,held):
    z,u,v,w,tail=base
    adverse=held and scenario in ("harder_mix","joint_shift")
    types=np.searchsorted(np.cumsum(P1 if adverse else P0),u)
    x=z.copy()
    if scenario=="common":
        return x,types
    # Margins are design stressors, not class estimates for H or B.
    offset=np.array([0,.12,.42,.70,.12,.18,.28,.26])[types]
    x+=offset[:,None]*np.array([.8,1.])
    difficult=np.isin(types,[2,3,4,5,6,7])
    if scenario!="heterogeneous":
        # t5 component scaled to unit variance. Apply before observation penalties.
        x[difficult]+=z[difficult]*(np.sqrt(3/tail[difficult,None])-1)
    survey=v<(.65 if held and scenario in ("survey_shift","joint_shift") else .15)
    sparse=w<(.68 if held and scenario in ("cadence_shift","joint_shift") else .20)
    x[survey]+=[.07,.16]
    x[sparse]+=[.09,.20]
    x[sparse & difficult]+=[.04,.14]
    return x,types


def run(folder,trials=TRIALS,conditioned=False):
    npos = 100 if conditioned else N
    assert power.P["minimum_calibration_negatives"] == K and power.P["minimum_negatives"] == M
    assert power.rank(K, .01) == 15 and np.isclose(sum(P0),1) and np.isclose(sum(P1),1)
    assert list(power.P["positive_minima"].values()) == [30,30,15,10,15]
    assert list(power.P["negative_types"]) == [c for c in CLASS if c != "Iax"]
    folder.mkdir()
    rng=np.random.default_rng(220610)
    rows=[]
    aggregate={s:np.zeros((len(CLASS),3),dtype=int) for s in SCENARIOS}
    for i in range(trials):
        cal=negatives(rng,K)
        test=negatives(rng,M)
        cats=(np.repeat(np.arange(5),[30,30,15,10,15]) if conditioned else
              rng.choice(5,npos,p=[.30,.30,.15,.10,.15]))
        ordinary=cats<2
        counts=np.bincount(cats,minlength=5)
        floors=bool(np.all(counts>=[30,30,15,10,15]))
        h=rng.standard_normal(npos)
        b=.95*h+np.sqrt(1-.95**2)*rng.standard_normal(npos)
        offsets=np.array([-.12,-.12,.28,.08,.02])[cats]
        ph=h+ndtri(.18)-ndtri(LIMIT)+offsets
        pb=b+ndtri(.70)-ndtri(LIMIT)+offsets
        for label in SCENARIOS:
            calibration,_=shift(cal,label,False)
            negative,kind=shift(test,label,True)
            threshold=np.partition(calibration,-15,axis=0)[-15]
            hc,bc=ph>threshold[0],pb>threshold[1]
            alarms=negative>threshold
            for j,mask in enumerate([np.ones(M,bool),alarms[:,0],alarms[:,1]]):
                aggregate[label][:,j]+=np.bincount(kind[mask],minlength=len(CLASS))
            fp=int(alarms[:,1].sum())
            tp=int(bc.sum())
            fpr_ok=fp<=M*32//1410 and betaincinv(fp+1,M-fp,.95)<=LIMIT
            ppv_ok=power.lower(tp,npos,fp,M)>=.7
            win=bc & ~hc
            loss=hc & ~bc
            # Coverage below applies to the evaluation controls.
            # Iax is nested within peculiar_Ia for qualification coverage.
            representative=set(np.where(kind==3,2,kind))=={0,1,2,4,5,6,7}
            ok=floors and representative
            gain=(win.sum()-loss.sum())/npos>=.05
            paired=(not loss.any() and power.paired(npos,int(win.sum())) and
                    power.paired(int(ordinary.sum()),int((win&ordinary).sum())) and
                    all((win&(cats==c)).any() for c in [0,1]))
            auc=power.partial(pb[None,:],negative[None,:,1])[0]>power.partial(ph[None,:],negative[None,:,0])[0]
            rows.append([label,i,threshold[1],fp/M,tp/npos,ok,fpr_ok,ppv_ok,gain,paired,auc,
                         ok and fpr_ok and ppv_ok and gain and paired and auc])
    a=pd.DataFrame(rows,columns="scenario trial cut FPR sensitivity eligible fpr_pass precision_pass margin paired_no_loss_ordinary pauc joint".split())
    screen.save(folder/"trials.csv.gz",a)
    out=a.groupby("scenario",sort=False).mean().drop(columns="trial")
    for s,g in a.groupby("scenario"):
        count=int(g.joint.sum())
        out.loc[s,"successes"]=count
        out.loc[s,"low"]=betaincinv(count,trials-count+1,.025) if count else 0.
        out.loc[s,"high"]=betaincinv(count+1,trials-count,.975) if count<trials else 1.
    screen.save(folder/"adverse.csv",out.reset_index())
    screen.save(folder/"negative_classes.csv",[dict(scenario=s,category=c,parents=int(n),H_FP=int(a),B_FP=int(b),
                 H_FPR=a/n,B_FPR=b/n) for s,v in aggregate.items() for c,(n,a,b) in zip(CLASS,v)])
    print(out[["FPR","sensitivity","fpr_pass","precision_pass","joint"]].round(4))


def accrual(folder):
    # External aggregate BTS reference, Perley et al. 2020, Table 1.
    years=(pd.Timestamp("2020-07-16")-pd.Timestamp("2018-06-01")).days/365.25
    rate=76/years
    # Sensitivity to mix estimated separately from whole calendar years in the public export.
    b=pd.read_csv(screen.D/"identity/screen.csv",keep_default_na=False)
    b=b[b.source=="BTS"].copy()
    b["year"]=pd.to_datetime(b.epoch,unit="D",origin="1858-11-17").dt.year
    b=b[b.year.between(2019,2025)]
    kinds=["Ib","Ic","Ic-BL","Ibn","Ib/c"]
    counts=pd.crosstab(b.year,b.subtype).reindex(columns=kinds,fill_value=0)
    screen.save(folder/"historical_mix.csv",counts.reset_index())
    values=counts.sum().to_numpy()
    rows=[]
    for mix,p in [("v101",[.30,.30,.15,.10,.15]),("BTS_label_mix",values/values.sum())]:
        for efficiency in [.5,.75,1.]:
            for k in range(1,21):
                mean=k*rate*efficiency
                marginal=poisson.sf(np.array([30,30,15,10,15])-1,mean*np.array(p))
                rows.append(dict(mix=mix,retention=efficiency,years=k,positive_rate=rate*efficiency,
                                 expected_Ibc=mean,probability_100=poisson.sf(99,mean),
                                 probability_180=poisson.sf(179,mean),all_positive_floors=np.prod(marginal),
                                 **dict(zip(kinds,marginal))))
    screen.save(folder/"accrual.csv",rows)


if __name__=="__main__":
    folder=Path(sys.argv[1])
    if len(sys.argv) == 3 and sys.argv[2] == "--conditioned":
        run(folder,conditioned=True)
    elif len(sys.argv) == 2:
        run(folder)
        accrual(folder)
    else:
        raise ValueError("Expected a fresh directory and optionally --conditioned")
