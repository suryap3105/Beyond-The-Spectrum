"""PHASE-ZTF V10: parent-level multiband heads with a no-redshift fallback."""
from dataclasses import dataclass
import numpy as np
from lightgbm import LGBMClassifier
from scipy.special import expit, logit, softmax
from scipy.optimize import minimize_scalar

CL = ["Ia","II","Ibc"]
SEED = 101216
CANDIDATES = ("gr","gr+z+host","gr+z+host+post")
STRENGTHS = (0., .25, .50)


def curve(y,p):
    """AP, partial ROC area and realizable low-FPR recall, preserving ties."""
    y = np.asarray(y)==2
    if not y.any() or y.all():
        return (np.nan,)*3
    order = np.argsort(-p,kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[order])),len(y)-1]
    tp = np.cumsum(y[order])[ends]
    fp = ends+1-tp
    x = np.r_[0.,fp/(~y).sum()]
    r = np.r_[0.,tp/y.sum()]
    ap = np.sum(np.diff(r)*tp/(ends+1))
    inside = x<=.02
    area = np.trapz(np.r_[r[inside],np.interp(.02,x,r)],np.r_[x[inside],.02])/.02
    return float(ap),float(area),float(max(r[inside]))


def decisions(p,cut):
    valid = np.isfinite(p).all(axis=1)
    d = np.full(len(p),-1,dtype=int)
    d[valid] = np.where(p[valid,2]>=cut,2,p[valid,:2].argmax(axis=1))
    return d


def cutoff(y,p):
    # Fit a fixed decision on a separate threshold role. No calls is valid.
    pos = y==2
    order = np.argsort(-p,kind="stable")
    s = p[order]
    ends = np.r_[np.flatnonzero(np.diff(s)),len(s)-1]
    tp = np.cumsum(pos[order])[ends]
    fp = ends+1-tp
    tpr = tp/pos.sum()
    fpr = fp/(~pos).sum()
    ok = (tp>0) & (fpr<=.02) & (.083*tpr >= .70*(.083*tpr+.917*fpr))
    if not ok.any():
        return float(np.nextafter(1.,np.inf))
    return float(s[ends[np.argmax(np.where(ok,tp,-1))]])


def temperature(y,p):
    logp = np.log(p.clip(1e-12))
    def loss(t):
        q = softmax(logp/t,axis=1)
        return -np.log(q[np.arange(len(y)),y].clip(1e-12)).mean()
    return float(minimize_scalar(loss,bounds=(.4,5.),method="bounded").x)


def calibrated(p,t):
    return softmax(np.log(p.clip(1e-12))/t,axis=1)


def learner(seed):
    return LGBMClassifier(n_estimators=65,learning_rate=.065,num_leaves=11,
        max_depth=5,min_child_samples=19,reg_lambda=3.,max_bin=63,
        verbosity=-1,random_state=seed,n_jobs=1,force_col_wise=True)


@dataclass
class Predictor:
    fields: tuple
    model: object
    binary: object
    offset: float

    def raw(self,x,ix):
        a = matrix(x,ix,self.fields)
        p = self.model.predict_proba(a)
        pair = logit(self.binary.predict_proba(a)[:,1].clip(1e-9,1-1e-9))+self.offset
        return p,pair


def matrix(x,ix,fields):
    return np.ascontiguousarray(np.column_stack([x[k][ix] for k in fields]),dtype=np.float32)


def fit(x,y,idx,fields,seed=SEED):
    a = matrix(x,idx,fields)
    truth = y[idx]
    counts = np.bincount(truth,minlength=3)
    if np.any(counts==0):
        raise ValueError("Fit requires all three families")
    w = counts[truth].astype(float)**-.5
    head = learner(seed).fit(a,truth,sample_weight=w/w.mean())
    use = truth!=0
    pair = learner(seed+1).fit(a[use],truth[use]==2)
    offset = -.5*np.log(counts[2]/counts[1])
    return Predictor(tuple(fields),head,pair,offset)


def reconcile(raw,strength):
    p, pair = raw
    if not strength:
        return p
    a = np.log(p.clip(1e-12))
    delta = strength*(pair-(a[:,2]-a[:,1]))/(1+2*strength)
    a[:,2] += delta
    a[:,1] -= delta
    return softmax(a,axis=1)


@dataclass
class Forecast:
    head: Predictor
    strength: float
    temp: float
    cut: float

    @property
    def name(self):
        return "+".join(self.head.fields)+f"@{self.strength:.2f}"

    def predict(self,x,ix):
        raw = self.head.raw(x,ix)
        return calibrated(reconcile(raw,self.strength),self.temp)


def candidate_fits(x,y,roles,fields,seed=SEED,strengths=STRENGTHS):
    tr,ca,th,sel = roles
    head = fit(x,y,tr,fields,seed)
    raw = head.raw(x,np.r_[ca,th,sel])
    a,b = len(ca),len(ca)+len(th)
    for strength in strengths:
        p = reconcile(raw,strength)
        t = temperature(y[ca],p[:a])
        q = calibrated(p,t)
        cut = cutoff(y[th],q[a:b,2])
        selection = q[b:]
        ap,area,low = curve(y[sel],selection[:,2])
        loss = -np.log(selection[np.arange(len(sel)),y[sel]].clip(1e-12)).mean()
        yield Forecast(head,strength,t,cut),dict(AP=ap,partial=area,low=low,loss=loss,
                                               score=ap+area)


def choose(x,y,roles,seed=SEED):
    results = []
    for name in CANDIDATES:
        results.extend(candidate_fits(x,y,roles,name.split("+"),seed))
    # All contenders compete on the same selection parents. Simpler wins exact ties.
    winner = max(results,key=lambda r:r[1]["score"])[0]
    return winner,results


def split(y,idx,seed=SEED):
    rng = np.random.default_rng(seed)
    groups = [[] for _ in range(4)]
    for k in range(3):
        ids = rng.permutation(idx[y[idx]==k])
        if len(ids)<10:
            raise ValueError("Too few training parents to separate roles")
        for g,part in zip(groups,np.split(ids,np.floor(len(ids)*np.array([.60,.72,.84])).astype(int))):
            g.extend(part)
    return tuple(np.array(sorted(g),int) for g in groups)


def resample(rng,y,idx):
    return np.concatenate([rng.choice(ids,len(ids),replace=True)
                           for k in range(3) if len(ids:=idx[y[idx]==k])])


def assess(y,p,d):
    y,p,d = np.asarray(y),np.asarray(p),np.asarray(d)
    ok = d>=0
    if not (np.isfinite(p).all(1)==ok).all() or not np.allclose(p[ok].sum(1),1):
        raise ValueError("Unsupported forecasts must be blank and supported probabilities normalized")
    positives = y==2
    tp = int((positives & (d==2)).sum())
    fp = int((~positives & (d==2)).sum())
    ratio = lambda a,b:float(a/b) if b else np.nan
    recall = ratio(tp,sum(positives))
    rate = ratio(fp,sum(~positives))
    ap,area,low = curve(y[ok],p[ok,2])
    loss = -np.log(p[ok,y[ok]].clip(1e-12))
    brier = (p[ok,2]-positives[ok])**2
    f1 = [ratio(2*((y==k)&(d==k)).sum(),(y==k).sum()+(d==k).sum()) for k in range(3)]
    return dict(enrolled=len(y),supported=int(ok.sum()),Ibc=int(positives.sum()),
        supported_Ibc=int(sum(positives&ok)),TP=tp,FP=fp,recall=recall,FPR=rate,
        precision=ratio(tp,tp+fp),precision_083=ratio(.083*recall,.083*recall+.917*rate),
        AP=ap,partial=area,low=low,macro_F1=float(np.mean(f1)),
        loss=float(loss.mean()) if len(loss) else np.nan,
        balanced=float(np.mean([loss[y[ok]==k].mean() for k in range(3)])) if len(set(y[ok]))==3 else np.nan,
        brier=float(brier.mean()) if len(brier) else np.nan)
