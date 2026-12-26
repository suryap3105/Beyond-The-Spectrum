"""Block resampling for distinct events within common galaxies."""
import numpy as np
import pandas as pd


def signflip(delta):
    # Flip all paired differences in a host together. Integer-valued exact null.
    effect = abs(int(delta.sum()))
    if effect == 0:
        return 1.0
    counts = np.array([1.])
    for weight in abs(delta[delta!=0]).astype(int):
        counts = (np.pad(counts,(0,weight)) + np.pad(counts,(weight,0))) / 2
    deviations = abs(2*np.arange(len(counts))-(len(counts)-1))
    return float(counts[deviations>=effect].sum())


def adjust(rec, y, candidate, control, keys, config):
    blocks, names = pd.factorize(keys)
    if (blocks<0).any():
        raise ValueError("Unknown host must have its own parent key")
    rec.update(host_blocks=len(names), repeated_members=len(blocks)-len(names),
               block_p_TP=rec["paired_p_TP"], block_p_FP=rec["paired_p_FP"])
    if len(names)==len(keys):
        return
    d,h=np.asarray(candidate,bool),np.asarray(control,bool)
    # Sufficient statistics per galaxy retain TP/FP covariance even in mixed hosts.
    indicators=np.stack([y,~y,d&y,d&~y,d&~h&y,h&~d&y,d&~h&~y,h&~d&~y],axis=1)
    counts=np.zeros((len(names),8),dtype=int)
    np.add.at(counts,blocks,indicators)
    patterns, freq=np.unique(counts,axis=0,return_counts=True)
    draws=np.random.default_rng(config["bootstrap_seed"]).multinomial(
        len(names),freq/len(names),size=config["bootstrap_draws"]) @ patterns
    n,m,tp,fp,g,l,a,r=draws.T
    for tag,j,w,z in [("TP",4,g,l),("FP",6,a,r)]:
        if np.isfinite(rec["paired_p_"+tag]):
            rec["block_p_"+tag]=signflip(counts[:,j]-counts[:,j+1])
    def envelope(label,data,den=None):
        low,high=label+"_low",label+"_high"
        if not np.isfinite(rec[low]):
            return
        if den is None:
            lo,hi=np.quantile(data,[.025,.975])
        else:
            lo=np.quantile(np.divide(data,den,out=np.zeros(len(data)),where=den>0),.025)
            hi=np.quantile(np.divide(data,den,out=np.ones(len(data)),where=den>0),.975)
        rec[low],rec[high]=min(rec[low],lo),max(rec[high],hi)
    for key,data,den in [("sensitivity",tp,n),("FPR",fp,m),("observed_precision",tp,tp+fp),
                       ("gained_fraction",g,n),("lost_fraction",l,n),("added_FP_fraction",a,m),
                       ("removed_FP_fraction",r,m)]:
        envelope(key,data,den)
    prior=config["prior"]
    envelope("standardized_precision_083",prior*tp*m,prior*tp*m+(1-prior)*fp*n)
    envelope("delta_TP",g-l)
    envelope("delta_FP",a-r)
    if np.isfinite(rec["delta_sensitivity"]):
        delta=(g-l)/np.maximum(1,n)
        rec["delta_sensitivity_low"]=min(rec["delta_sensitivity_low"],np.quantile(np.where(n,delta,-1),.025))
        rec["delta_sensitivity_high"]=max(rec["delta_sensitivity_high"],np.quantile(np.where(n,delta,1),.975))
    if np.isfinite(rec["FPR_upper95"]):
        rec["FPR_upper95"]=max(rec["FPR_upper95"],np.quantile(np.divide(fp,m,out=np.ones(len(m)),where=m>0),.95))
