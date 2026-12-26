"""Matched sensitivity. Preserve registry-by-class totals and the paired scores within an outer cohort."""
from power import library,geometry,at,prep,limit,shifted
from base import *
from concurrent.futures import ProcessPoolExecutor

def inner(z,parents,rng):
    n=len(parents)
    ids=parents[rng.integers(n,size=(NBOOT,n),dtype=np.int32)]
    cells=sum(map(len,z))
    ids+=np.arange(NBOOT,dtype=np.int32)[:,None]*cells
    w=np.bincount(ids.ravel(),minlength=cells*NBOOT).reshape(NBOOT,cells).T.astype(np.int32)
    wp,wn=w[:len(z[0])],w[len(z[0]):]
    valid=(wp.sum(0)>0)&(wn.sum(0)>0)
    scores=[]
    for col in (0,1):
        cfg=geometry(z[0][:,col],z[1][:,col])
        v=np.full(NBOOT,np.nan)
        v[valid]=at(prep(wp[:,valid],wn[:,valid],cfg),cfg[-1])
        scores.append(v)
    return scores[0]-scores[1]

def truth(z):
    vals=[]
    for col in (0,1):
        _,_,tp,fp=geometry(z[0][:,col],z[1][:,col])
        vals.append(np.mean(tp/(tp+fp)))
    return vals[0]-vals[1]
def task(arg):
    z,groups,start,end=arg
    rows=[]
    for j in range(start,end):
        rng=np.random.default_rng([SEED,2,j])
        all_ids=[];strat=0
        for pi,ni in groups:
            ids=np.r_[rng.choice(pi,size=len(pi)),rng.choice(ni,size=len(ni))].astype(np.int32)
            all_ids.append(ids)
            strat=strat+(len(pi)/len(z[0]))*inner(z,ids,rng)
        pooled=inner(z,np.concatenate(all_ids),rng)
        s=strat[np.isfinite(strat)];q=pooled[np.isfinite(pooled)]
        rows.append(dict(outer=j,valid_stratified=len(s),valid_pooled=len(q),stratified_lower=limit(s),pooled_lower=limit(q)))
    return rows

def execute(out):
    age=OUT/"age"
    require(json.loads((age/"rule.json").read_text())["age_triggered"],"No trigger")
    m=development()[2]
    z=library(m);p=len(z[0])
    flag=m.registry_screen
    groups=[(np.flatnonzero(flag[m.y.eq(1)].eq(b)),p+np.flatnonzero(flag[m.y.eq(0)].eq(b))) for b in (False,True)]
    s=sum((len(pi)/p)*truth((z[0][pi],z[1][ni-p])) for pi,ni in groups)
    est=read(age,"registry_AP")
    require(abs(s-est[est.stratum.eq("positive_share_weighted")&est.arm.eq("difference")].value.iloc[0])<1e-12,"Weighted contrast")
    d=truth(z)
    jobs=[(z,groups,i,min(i+25,P["simulations"])) for i in range(0,P["simulations"],25)]
    rows=[]
    with ProcessPoolExecutor(max_workers=P["workers"]) as pool:
        for batch in pool.map(task,jobs):rows.extend(batch)
    f=pd.DataFrame(rows)
    save(out,"joint_draws",f)
    a=s-f.stratified_lower.fillna(-np.inf).to_numpy()
    b=d-f.pooled_lower.fillna(-np.inf).to_numpy()
    estimates=[];ref=[]
    for name,v in (("stratified_fixed_shape",a),("joint_fixed_shape",np.maximum(a,b))):
        r,q=shifted("matched_empirical",name,len(m),p,v)
        estimates.append(r);ref+=q
    save(out,"power",estimates);save(out,"references",ref)
    print(estimates,flush=True)

if __name__=="__main__":
    with run("strat_power") as out:execute(out)
