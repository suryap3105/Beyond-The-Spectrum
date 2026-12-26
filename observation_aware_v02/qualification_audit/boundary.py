"""Synthetic host stress and an independent, conservative review flag. No study inputs."""
import sys
from pathlib import Path
from scipy.special import rel_entr
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qualification_audit.check import stats, screen


def endpoint(success, count, largest, tail, upper):
    """Invert a bounded independent-block Chernoff tail for fixed host sizes."""
    if not (0 <= success <= count and 1 <= largest <= count and 0 < tail < .5):
        raise ValueError("Invalid denominator, host size or tail")
    x = success/count
    target = -np.log(tail)*largest/count
    inside, outside = x, float(upper)
    # Retain the conservative endpoint even at x=0 and x=1.
    for _ in range(70):
        p = (inside+outside)/2
        if rel_entr(x,p)+rel_entr(1-x,1-p) >= target:
            outside = p
        else:
            inside = p
    return outside


def diagnostic(y, alert, keys):
    if pd.isna(keys).any():
        raise ValueError("Unresolved host keys must be reviewed before a dependence calculation")
    result = {}
    for name,mask in [("sensitivity",y),("FPR",~y)]:
        _,counts = np.unique(keys[mask], return_counts=True)
        if not len(counts):
            raise ValueError("Both classes required")
        args = (int(alert[mask].sum()),int(mask.sum()),int(counts.max()))
        result[name+"_largest"] = args[2]
        result[name+"_low"] = endpoint(*args,.025,False)
        result[name+"_high"] = endpoint(*args,.025,True)
        if name=="sensitivity":
            tl,th = endpoint(*args,.0125,False),endpoint(*args,.0125,True)
        else:
            fl,fh = endpoint(*args,.0125,False),endpoint(*args,.0125,True)
            result["FPR_upper95"] = endpoint(*args,.05,True)
    result["standardized_precision_083_low"] = stats.standardized(tl,fh)
    result["standardized_precision_083_high"] = stats.standardized(th,fl)
    return result


def fixtures(out):
    p = stats.P
    y = np.arange(2300)<100
    pos = np.repeat(list(p["positive_minima"]),list(p["positive_minima"].values()))
    neg = np.resize(list(p["negative_types"]),2200)
    sub = np.r_[pos,neg]
    truth = ["Ibc"]*100+[p["negative_types"][k] for k in neg]
    rows = []
    for case,block,fp in [("independent",1,24),("concentrated",10,24),("mixed_hosts",10,24),
                          ("zero_two",2,0),("zero_ten",10,0),("zero_twenty",20,0)]:
        host = np.arange(len(y))//block
        if case=="mixed_hosts":
            host[:100] = host[100::22]
        # Spread benefits across all positive subtypes, allowing both ordinary gains.
        a = np.r_[np.arange(100)%5<2,np.arange(2200)<min(20,fp)]
        b = np.r_[np.arange(100)%5<3,np.arange(2200)<fp]
        frame = pd.DataFrame(dict(subtype=sub,truth=truth,host_key=host,parent=np.arange(len(y))))
        calls = pd.DataFrame(np.c_[a,b], columns=pd.MultiIndex.from_product(
                        [["independent_five_rotation"],["binding"],["A","B"]]))
        scores = pd.DataFrame(dict(A=a.astype(float),B=b.astype(float)))
        metrics = stats.evaluate(frame,calls,stats.populations(frame))
        decision = stats.gate(frame,scores,metrics,True)
        primary = metrics.query("scope=='all' and model=='B'").iloc[0]
        assert decision["checks"]["FPR_upper_bound"] == (primary.FPR_upper95<=stats.budget("binding"))
        assert decision["checks"]["precision_lower_bound"] == (primary.standardized_precision_083_low>=.7)
        assert len(metrics)==14 and (metrics.repeated_members.gt(0) == (block>1)).all()
        flag = diagnostic(y,b,host)
        if fp==0:
            exact = 1-.05**(block/2200)
            assert np.isclose(exact,flag["FPR_upper95"]) and primary.FPR_upper95<exact
        rows.append(dict(fixture=case,FP=fp,block_size=block,registered_fpr_guard=decision["checks"]["FPR_upper_bound"],
              review_fpr_guard=flag["FPR_upper95"]<=stats.budget("binding"),
              **{"registered_"+k:primary[k] for k in flag if k in primary},
              **{"review_"+k:v for k,v in flag.items()}))
    a = pd.DataFrame(rows)
    assert a.registered_fpr_guard.tolist()[:2]==[True,False]
    assert a.registered_fpr_guard.iloc[-1] and not a.review_fpr_guard.iloc[-1]
    out.mkdir()
    screen.save(out/"stress.csv",a)
    print(a[["fixture","registered_FPR_upper95","review_FPR_upper95","registered_fpr_guard","review_fpr_guard"]])


if __name__=="__main__":
    fixtures(Path(sys.argv[1]))
