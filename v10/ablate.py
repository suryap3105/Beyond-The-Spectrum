"""Matched factorial contrasts, cadence pairs, subtype and external channel studies."""
from math import factorial
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold
from models import SEED,CL,decisions,assess,candidate_fits,split,choose,resample,curve
from study import O,F,I,opened,areas,get_controls,frame,deploy,codes

FACTORS = ["redshift_and_rest_frame","host_colours","posterior","II_Ibc_specialist"]
STATS = ["AP","partial","low"]
PAIRS = []
SCORES = []
PRED = []

def predict(m,x,j):
    p = m.predict(x,j)
    return p,decisions(p,m.cut)

def record(arm,group,y,p,d,ids=None):
    k = assess(y,p,d)
    for c in (0,1):
        j = ((y==c)|(y==2))&(d>=0)
        k[CL[c]+"_boundary"] = curve(y[j],p[j,2]/p[j][:,[c,2]].sum(axis=1))[0]
    SCORES.append(dict(arm=arm,subset=group,**k))
    if ids is not None:
        t = pd.DataFrame(p,columns=CL)
        PRED.append(t.assign(object_id=ids,arm=arm,subset=group,truth=y,decision=d))

def compare(name,group,y,p1,p2,n=1000):
    assert np.isfinite(p1).all() and np.isfinite(p2).all()
    rng = np.random.default_rng(SEED)
    def gap(j):
        return np.array(curve(y[j],p2[j,2]))-curve(y[j],p1[j,2])
    j = np.arange(len(y))
    a = gap(j)
    values = [gap(resample(rng,y,j)) for _ in range(n)]
    lo,hi = np.quantile(values,[.025,.975],axis=0)
    for k,key in enumerate(STATS):
        PAIRS.append(dict(contrast=name,subset=group,n=len(j),Ibc=sum(y==2),
                    metric=key,delta=a[k],lower=lo[k],upper=hi[k]))

def weights():
    w = np.zeros((4,16))
    for k in range(4):
        for mask in range(16):
            if mask & (1<<k):
                continue
            s = mask.bit_count()
            a = factorial(s)*factorial(3-s)/factorial(4)
            w[k,mask] -= a
            w[k,mask|(1<<k)] += a
    return w

def factor_study(h,x,y,roles,te,tests):
    scores = {}
    for bits in range(8):
        fields = ["gr"]+[k for i,k in enumerate(["z","host","post"]) if bits & (1<<i)]
        for m,_ in candidate_fits(x,y,roles,fields,strengths=[0.,.5]):
            p,d = predict(m,x,te)
            label = bits + 8*int(bool(m.strength))
            scores[label] = p,d
            for group in ["matched","usable","added","dense","host","binary"]:
                j = tests[group]
                record(f"{label:02d} "+m.name,group,y[te][j],p[j],d[j],h.index[te[j]] if group=="usable" else None)
    rows = []
    w = weights()
    for group in ["usable","matched","added"]:
        j = tests[group]
        t = y[te][j]
        probs = np.stack([scores[k][0][j,2] for k in range(16)])
        rng = np.random.default_rng(SEED)
        def evaluate(ix):
            return np.array([curve(t[ix],p[ix]) for p in probs])
        ix = np.arange(len(t))
        val = evaluate(ix)
        point = w@val
        assert np.allclose(point.sum(0),val[-1]-val[0])
        vals = np.stack([w@evaluate(resample(rng,t,ix)) for _ in range(1000)])
        lo,hi = np.quantile(vals,[.025,.975],axis=0)
        for k,factor in enumerate(FACTORS):
            for a,metric in enumerate(STATS):
                rows.append(dict(subset=group,n=len(t),Ibc=sum(t==2),factor=factor,
                    metric=metric,contribution=point[k,a],lower=lo[k,a],upper=hi[k,a],
                    top_share=np.mean(vals[:,:,a].argmax(axis=1)==k),
                    drop_one_gain=val[15,a]-val[15^(1<<k),a]))
    effects = pd.DataFrame(rows)
    effects.to_csv(O/"contributions.csv",index=False)
    print(effects.query("metric=='AP'").round(4).to_string(index=False),flush=True)
    return scores

def historic(h,x,y,roles,te,tests,scores):
    best,blind = joblib.load(O/"v10.joblib")
    ctl = get_controls(h,te)
    g = tests["matched"]
    compare("V10_minus_fixed_F0","matched",y[te][g],ctl["F0"][0][g],ctl["V10"][0][g])
    tr = roles[0]
    variants = dict(development_only=h["sample"].eq("development"),
        exclude_IIb=h.subtype.ne("SN IIb"),original_detection_cut=h.Q_D,
        exclude_added_Ib_Ic=~(h.subtype.isin(["SN Ib","SN Ic"]) & h["sample"].ne("development")))
    status=[]
    for tag,mask in variants.items():
        r = (tr[mask.to_numpy()[tr]],*roles[1:])
        status.append(dict(comparison=tag,removed=len(tr)-len(r[0]),estimable=len(tr)>len(r[0])))
        if len(tr)==len(r[0]):
            continue
        m = next(candidate_fits(x,y,r,best.head.fields,strengths=[best.strength]))[0]
        p,d = predict(m,x,te)
        ref,rd = predict(best,x,te)
        print(tag,"training parents removed",len(tr)-len(r[0]),flush=True)
        for group in ["usable","matched","added"]:
            j=tests[group]
            record(tag,group,y[te][j],p[j],d[j],h.index[te[j]] if group=="usable" else None)
            compare("all_training_minus_"+tag,group,y[te][j],p[j],ref[j])
    pd.DataFrame(status).to_csv(O/"training_support.csv",index=False)
    # Paired views preserve eligible training, temperature and threshold populations.
    for name,alt in [("cadence","thin"),("signed_union","union")]:
        keep = h["ok_"+alt].to_numpy()
        if alt=="union":
            keep = keep & h.forced.gt(0).to_numpy()
            # Only a small minority have paired historical forced visits.
            # Fall back to detections on the remainder, in both training views.
            r = roles
        else:
            r = tuple(ix[keep[ix]] for ix in roles)
        pair = ["gr",alt] if alt=="union" else [alt,"gr"]
        # No posterior or original rest-frame information can leak into the thin view.
        stats = [predict(next(candidate_fits(x,y,r,[k,"host"],strengths=[.5]))[0],x,te) for k in pair]
        for group in ["usable","matched","added","dense"]:
            j = tests[group] & keep[te]
            for label,(p,d) in zip(pair,stats):
                record(name+"_"+label,group,y[te][j],p[j],d[j],h.index[te[j]] if group=="usable" else None)
            compare(name,group,y[te][j],stats[0][0][j],stats[1][0][j])
    k = tests["host"]
    compare("host_on","host",y[te][k],scores[13][0][k],scores[15][0][k])
    # Separate IIb-inclusive endpoint. Relabel both training and evaluation only here.
    target = y.copy()
    target[h.subtype.eq("SN IIb").to_numpy()] = 2
    control = ctl["V10"]
    model = next(candidate_fits(x,target,roles,best.head.fields,strengths=[best.strength]))[0]
    bx = next(candidate_fits(x,target,roles,["gr"],strengths=[0.]))[0]
    p,d,_ = deploy(model,bx,x,te,h.ok_gr.to_numpy()[te])
    for group in ["usable","matched"]:
        j = tests[group]
        g = "IIb_inclusive_"+group
        record("unchanged",g,target[te][j],control[0][j],control[1][j])
        record("retrained",g,target[te][j],p[j],d[j],h.index[te[j]])
        compare("IIb_retrained",g,target[te][j],control[0][j],p[j])

def crossvalidate(h,x,y,idx,names,tag,experiment=False):
    kfold = StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    preds = {nm:(np.full((len(idx),3),np.nan),np.full(len(idx),-1)) for nm in names}
    folds = np.full(len(idx),-1)
    for k,(a,b) in enumerate(kfold.split(idx,y[idx])):
        r = split(y,idx[a],SEED+17*k)
        folds[b]=k
        if experiment:
            win,candidates = choose(x,y,r,SEED+k)
        for nm,(p,d) in preds.items():
            if experiment:
                m = win if nm=="nested" else candidates[0][0]
                p[b],d[b],_ = deploy(m,candidates[0][0],x,idx[b],np.ones(len(b),bool))
            else:
                m = next(candidate_fits(x,y,r,nm.split("+"),seed=SEED+k,strengths=[0.]))[0]
                p[b],d[b] = predict(m,x,idx[b])
            record(nm,tag+"_fold"+str(k),y[idx[b]],p[b],d[b])
    assert np.all(folds>=0) and h.parent.iloc[idx].is_unique
    for nm,(p,d) in preds.items():
        record(nm,tag,y[idx],p,d,h.index[idx])
        PRED[-1]["fold"] = folds
    return preds

def external():
    h = pd.read_csv(F/"nuclear.csv",index_col="object_id")
    with np.load(F/"nuclear.npz") as data:
        assert np.array_equal(data["ids"],h.index)
        x = {k:data[k] for k in data.files if k!="ids"}
    y = h.truth.map(codes).to_numpy(int)
    good = (h.included & h.ok_force).to_numpy()
    ix = np.flatnonzero(good)
    pair = crossvalidate(h,x,y,ix,["force","force+i"],"nuclear")
    compare("i_band","nuclear",y[ix],pair["force"][0],pair["force+i"][0])
    j = h.ok_i.to_numpy()[ix]
    for nm,(p,d) in pair.items():
        record(nm,"measured_i",y[ix][j],p[j],d[j])
    compare("i_band","measured_i",y[ix][j],pair["force"][0][j],pair["force+i"][0][j])
    for field in ["bright","thin"]:
        j = np.flatnonzero(good & h["ok_"+field].to_numpy())
        ps = crossvalidate(h,x,y,j,[field,"force"],"nuclear_"+field)
        compare("forced_minus_"+field,"nuclear_"+field,y[j],ps[field][0],ps["force"][0])
    # This checkpoint is for research on comparable forced data only.
    forced = next(candidate_fits(x,y,split(y,ix),["force"],strengths=[0.]))[0]
    joblib.dump(forced,O/"nuclear_forced.joblib",compress=2)
    print("External forced OOF",len(ix),sum(y[ix]==2),flush=True)

def run():
    h,x,y,roles,te = opened()
    tests = areas(h,te,y)
    scores = factor_study(h,x,y,roles,te,tests)
    historic(h,x,y,roles,te,tests,scores)
    ix = np.sort(np.concatenate(roles))
    pair = crossvalidate(h,x,y,ix,["blind","nested"],"historical",True)
    compare("selection_minus_blind","historical",y[ix],pair["blind"][0],pair["nested"][0])
    external()
    pd.DataFrame(SCORES).to_csv(O/"ablations.csv",index=False)
    pd.DataFrame(PAIRS).to_csv(O/"paired.csv",index=False)
    pd.concat(PRED).to_csv(O/"ablation_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(pd.DataFrame(PAIRS).query("metric=='AP'").round(4).to_string(index=False))

if __name__=="__main__":
    run()
