"""Prospective design simulation. Generates scores, never reads event data."""
from pathlib import Path
import json, math, csv, argparse
import numpy as np
from scipy.special import ndtri, ndtr, betaincinv
from scipy.stats import binom, betabinom
from functools import lru_cache

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"protocol.json").read_text())
BUDGET = 32/1410
TARGETS = [.005,.0075,.01,.0125,.015,BUDGET]
SEED = 804151
L = 2200


def rank(n, q):
    # Last column is v1.0.0, whose allowance counts negatives strictly above the boundary.
    return n*32//1410+1 if q == BUDGET else (n+1)*round(10000*q)//10000


def cutoff(x, k):
    return np.partition(x, -k, axis=1)[:, -k]


def assurance(n, q):
    k = rank(n,q)
    return dict(cal_neg=n, target=q, rank=k, mean_exceedance=k/(n+1),
                pass_FPR=betabinom.cdf(38,L,k,n+1-k),
                fixed_pass=binom.cdf(38,L,q),
                sensitivity_at_33=ndtr(ndtri(.33)-ndtri(BUDGET)+ndtri(q)))


def partial(pos, neg):
    # Raw partial ROC integral. Standardization is strictly increasing. No ties in the generator.
    m = neg.shape[1]
    width = m*BUDGET
    k = int(width)
    top = np.sort(np.partition(neg,-k-1,axis=1)[:, -k-1:],axis=1)[:,::-1]
    r = (pos[:,:,None] > top[:,None,:]).mean(axis=1)
    return (r[:,:k].sum(axis=1)+(width-k)*r[:,k])/m


@lru_cache(None)
def paired(n, gains):
    # Only zero-loss realizations can pass. This is the exact McNemar tail and
    # the registered paired multinomial bootstrap for that slice.
    if gains < 6 or n == 0:
        return False
    rng = np.random.default_rng(P["bootstrap_seed"])
    d = rng.multinomial(n,[gains/n,0.,1-gains/n],size=P["bootstrap_draws"])
    return 2.**(1-gains) < P["paired_alpha"] and np.quantile(d[:,0],.025)>0


def lower(tp,n,fp,m):
    a = np.where(tp==0,0.,betaincinv(np.maximum(tp,1),n-tp+1,.0125))
    b = np.where(fp==m,1.,betaincinv(fp+1,np.maximum(m-fp,1),.9875))
    return .083*a/(.083*a+.917*b)


def simulate(design, trials):
    ncal,n,m,rho,shift,mix = design
    rng = np.random.default_rng(SEED)
    minima = np.array(list(P["positive_minima"].values()))
    results = {}
    for start in range(0,trials,96):
        r = min(trials-start,96)
        base = rng.normal(size=(r,ncal))
        second = .92*base+np.sqrt(1-.92**2)*rng.normal(size=base.shape)
        nh = rng.normal(size=(r,m))
        nb = .92*nh+np.sqrt(1-.92**2)*rng.normal(size=nh.shape)+shift
        # Category labels are sampled without balancing. Condition on exact subtype
        # counts for floor scenarios. Natural scenarios sample both class mixtures.
        control_counts = rng.multinomial(m,[.57,.03,.04,.22,.04,.07,.03],r)
        if mix == "floor":
            cats = np.tile(np.repeat(np.arange(5),minima),(r,1))
            coverage = np.ones(r,bool)
        else:
            cats = rng.choice(5,size=(r,n),p=[.30,.30,.15,.10,.15])
            coverage = np.all(np.stack([(cats==i).sum(axis=1)>=k for i,k in enumerate(minima)]),axis=0)
        eligible = coverage & np.all(control_counts>0,axis=1)
        ordinary = cats<2
        offset = np.choose(cats,[-.12,-.12,.28,.08,.02])
        noise = rng.normal(size=(r,n))
        ph = noise + ndtri(.18)-ndtri(BUDGET)+offset
        latent = rho*noise + np.sqrt(1-rho*rho)*rng.normal(size=noise.shape)
        harea = partial(ph,nh)
        for q in TARGETS:
            k = rank(ncal,q)
            hcut, bcut = cutoff(base,k),cutoff(second,k)
            h = ph > hcut[:,None]
            fp = (nb>bcut[:,None]).sum(axis=1)
            budget = fp<=m*32//1410
            bound = (fp<m) & (betaincinv(fp+1,np.maximum(1,m-fp),.95)<=BUDGET)
            for t in [.33,.50,.70,.85]:
                pb = latent + ndtri(t)-ndtri(BUDGET)+offset
                b = pb>bcut[:,None]
                tp = b.sum(axis=1)
                precision = lower(tp,n,fp,m)>=.70
                g, lost = b & ~h, h & ~b
                noloss = ~lost.any(axis=1)
                gain = g.sum(axis=1)
                delta = gain-lost.sum(axis=1)
                meaningful = delta/n>=.05
                both = (g & (cats==0)).any(axis=1) & (g & (cats==1)).any(axis=1)
                overall = np.array([paired(n,int(x)) for x in gain])
                pooled = np.array([paired(int(c),int(x)) for c,x in
                                   zip(ordinary.sum(axis=1),(g & ordinary).sum(axis=1))])
                auc = partial(pb,nb)>harea
                # No H losses implies all branch non-regression checks, and makes
                # positive discordance the only nonzero category in the paired test.
                success = eligible & budget & bound & precision & noloss & meaningful & both & overall & pooled & auc
                measures = dict(mean_TPR=tp/n,mean_H_TPR=h.mean(axis=1),mean_FPR=fp/m,
                                eligible=eligible,count_pass=budget,FPR_pass=bound,precision_pass=precision,
                                no_loss=noloss,gain_pass=meaningful,paired_and_no_loss=overall&noloss,
                                ordinary_and_no_loss=both&pooled&noloss,pauc_gain=auc,joint=success)
                record = results.setdefault((t,q),{a:0. for a in measures})
                for key,v in measures.items():
                    record[key] += float(v.sum())
    for (t,q),raw in sorted(results.items()):
        s = int(raw["joint"])
        yield dict(cal_neg=ncal,positive=n,negative=m,subtype_mix=mix,rho=rho,negative_shift=shift,
                   nominal_TPR=t,target=q,rank=rank(ncal,q),trials=trials,passes=s,
                   **{a:b/trials for a,b in raw.items()},
                   joint_low=betaincinv(s,trials-s+1,.025) if s else 0.,
                   joint_high=betaincinv(s+1,trials-s,.975) if s<trials else 1.)


def save(path, rows):
    with path.open("x",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(folder):
    assert P["calibration_targets"]["binding"]==[1,100] and P["minimum_calibration_negatives"]==1500
    folder.mkdir()
    save(folder/"assurance.csv",[assurance(n,q) for n in [295,1500,3000] for q in TARGETS])
    rows = []
    for design in [(295,100,2200,.95,0,"floor"),(1500,100,2200,.95,0,"floor"),
                   (1500,100,2200,.70,0,"floor"),(1500,100,2200,.95,.20,"floor"),
                   (1500,100,2200,.95,0,"natural"),(1500,180,2200,.95,0,"natural"),
                   (3000,180,4000,.95,0,"natural")]:
        rows.extend(simulate(design,3000))
        print(design,flush=True)
    save(folder/"joint.csv",rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
