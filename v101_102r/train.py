"""Paired historical contrasts using frozen V10.5 training sizes and held-out parents."""
from weights import *
from math105 import fitcal,predict,fitcut,decide
import itertools
OUT=R/'fits'
def cases(rep=-1):
    pops=D["populations"]
    if rep>=0:return [('lgb',p,m) for p,m in [('original',0),('dated',0),('preserve',0),('survey',0),('matched',0),('survey',3)]]
    return [('lgb',p,m) for p in pops for m in (range(19) if p=='survey' else [0,3,15])] + [
        ('extra',p,m) for p in ['dated','preserve','survey'] for m in [0,3,15]]
def name(family,pop,m,a):return f"{family}_{pop}_{m:02}_{'flat' if a==0 else 'direct'}"
def paths(fam,pop,m,rep):
    return [0,3] if rep<0 and fam=='lgb' and pop in ['survey','dated','preserve'] and m in [0,3,15] else [0]
def init():
    global h,y,x
    h=read()
    y=h.truth.map(B.codes).to_numpy(int)
    x=load()
    assert np.array_equal(h.index,x['ids'])
def fitmodel(fam,a,y,t,w,seed,direct):
    clf,_=A.trainstage(fam,'flat',a,y,t,w,seed)
    other=A.trainstage(fam,'direct',a,y,t,w,seed)[0] if direct else None
    return clf,other
def forecast(models,a):
    flat,direct=models
    out=np.zeros((len(a),6));out[:,:3]=flat.predict_proba(a)
    if direct is not None:out[:,5]=direct.predict_proba(a)[:,1]
    return out
def calibrate(raw,y,q,nc,nt,arch):
    w=fitcal(raw[:nc],y[:nc],np.ones(nc,bool),arch,2)
    j=slice(nc,nc+nt)
    p=predict(raw[j],arch,2,w)
    cut=fitcut(p,y[j],q[j],np.ones(nt,bool),arch)[0][0]
    return np.r_[w,cut]
def score(raw,q,arch,params):
    p=predict(raw,arch,2,params[:2])
    d=decide(p,q,arch,params[2:],0)
    return p,d
def one(rep,k):
    label=f"{'outer' if rep<0 else 'resample'}_{k if rep<0 else rep:02}"
    fn=OUT/(label+".npz")
    stamp=B.sha(R/"plan.json")
    if fn.exists():
        with np.load(fn) as a:assert a['stamp'].item()==stamp
        return
    tr,ca,th,ix=roles(h,k,rep)
    v=np.r_[ca,th,ix]
    q=h.Q_D.to_numpy(bool)
    arrays=dict(stamp=stamp,train=tr,cal=ca,cut=th,ids=ix)
    ledger=[];match=[];params=[];cache={};tags=[]
    for fam,pop,m in cases(rep):
        if pop not in cache:
            t,w,log,pairs=sampling(h,tr,pop)
            cache[pop]=t,w
            assert set(t)<=set(tr) and h.clean.values[t].all()
            arrays[pop+"_train"]=t;arrays[pop+"_weight"]=w
            ledger.extend([dict(population=pop,**u) for u in log]);match.extend(pairs)
        t,w=cache[pop]
        a=mat(x,m);arches=paths(fam,pop,m,rep)
        seed=105061+k if rep<0 else 105541+rep
        cl=fitmodel(fam,a,y,t,w,seed,len(arches)==2)
        raw=forecast(cl,a[v])
        if rep<0 and fam=='lgb' and pop=='survey' and m in (0,1,2,3,4,7,8,11,12,15,16,17,18):
            joblib.dump(cl,OUT/f"model_{k}_{m}.joblib",compress=1)
        for arch in arches:
            tag=name(fam,pop,m,arch)
            par=calibrate(raw,y[v],q[v],len(ca),len(th),arch)
            p,d=score(raw[-len(ix):],q[ix],arch,par)
            assert np.allclose(p.sum(1),1.) and np.all(d>=0)
            tags.append(tag);params.append(par)
            arrays[tag]=np.column_stack([p,d])
            if rep<0 and fam=='lgb' and pop in ['survey','dated','preserve'] and m in [0,3,15]:
                arrays[tag+"_raw"]=raw[-len(ix):]
    if rep<0:
        pd.DataFrame(ledger).to_csv(OUT/(label+"_weights.csv"),index=False)
        pd.DataFrame(match).to_csv(OUT/(label+"_matches.csv"),index=False)
    tmp=fn.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**arrays,params=np.array(params),names=np.array(tags))
    tmp.replace(fn)
    print(label,len(tags),"scores",len(ix),"parents",flush=True)
def job(t):one(*t)
def inputs():
    return [ROOT/'v105/reproduction.json',P/'source.py',P/'prepare.py',P/'measure.py',P/'weights.py',P/'train.py',P/'design.json',
        *S.rglob('*.csv'),*S.rglob('*.gz'),S/'records.json',R/'roster.csv',R/'curves.joblib',R/'availability.csv',
        *(R/(k+'.npz') for k in ['nominal','cadence','dust','day30','day90','flux'])]
def main():
    OUT.mkdir(exist_ok=True)
    plan=R/'plan.json'
    if not plan.exists():C.lock(plan,inputs())
    C.verify(plan)
    with ProcessPoolExecutor(4,initializer=init) as pool:
        list(pool.map(job,[(-1,k) for k in range(5)]+[(i,i%5) for i in range(25)]))
    print('Finished five rotations and 25 paired refits',flush=True)
if __name__=="__main__":main()
