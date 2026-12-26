"""Secondary population contrasts. Classifier fits and all cutoffs remain frozen."""
from core103 import *
from cal103 import key
from score import groups
from score102 import ranks
def main():
    checkseal()
    h,x,y,tr,te,f=roster()
    h,y=B.join_labels(h,y,te)
    g=groups(h,y,te)
    sets={"original":np.flatnonzero(h.original.values[tr]),"dated":np.arange(len(tr))}
    for name in ["usable","matched","extra"]:
        sets[name]=len(tr)+np.flatnonzero(g[name])
    rows=[]
    with np.load(R/"forecast.npz",allow_pickle=False) as a:
        pred=a["p"];keys=list(a["keys"])
    for group,j in sets.items():
        t=y[np.r_[tr,te][j]]
        rng=np.random.default_rng(103040)
        cnt=np.ones((1001,len(t)),np.int16)
        for k in range(1,len(cnt)):
            cnt[k]=np.bincount(B.resample(rng,t,np.arange(len(t))),minlength=len(t))
        for fam in D["families"]:
            cache={pop:ranks(t,pred[keys.index(key(fam,pop)),j,2],cnt) for pop in D["populations"]}
            for left,right in [("original","expanded"),("expanded","preserve"),("original","preserve")]:
                v=cache[right]-cache[left]
                for k,metric in enumerate(["AP","low"]):
                    rows.append(dict(family=fam,group=group,before=left,after=right,metric=metric,delta=v[0,k],
                        lower=np.quantile(v[1:,k],.025),upper=np.quantile(v[1:,k],.975)))
    out=pd.DataFrame(rows)
    out.to_csv(R/"population.csv",index=False)
    print(out.query("group=='usable' and metric=='AP'").round(4).to_string(index=False))
if __name__=="__main__":main()
