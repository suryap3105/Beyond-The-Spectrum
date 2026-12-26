"""Small design stress test using the production block adjustment and gate."""
from frozen import pd,np,csv,Path,sys
from scipy.special import ndtri
from scipy.stats import binomtest
import outcomes as stats
from clusters import adjust
import power


def run(k=256):
    # Standardized Gaussian scores represent final five-rotation means.
    # A block has either one parent or two correlated parents in the same class.
    rng=np.random.default_rng(819)
    n,m,cal=100,2200,1500
    y=np.arange(n+m)<n
    sub=np.repeat(list(stats.P["positive_minima"]),list(stats.P["positive_minima"].values()))
    rows=[]
    for i in range(k):
        negative=rng.choice(list(stats.P["negative_types"]),size=m,p=[.57,.03,.04,.22,.04,.07,.03])
        frame=pd.DataFrame(dict(subtype=np.r_[sub,negative],truth=np.where(y,"Ibc","Ia")))
        for tag,target in [("calibration",cal),("qualification",n+m)]:
            noise=rng.normal(size=(target,2))
            host=rng.normal(size=(target//2,2))
            paired=np.sqrt(.55)*np.repeat(host,2,axis=0)+np.sqrt(.45)*noise
            joint=np.stack([noise,paired])
            rho=np.full(target,.92)
            if tag=="qualification":rho[:n]=.95
            joint[:,:,1]=rho*joint[:,:,0]+np.sqrt(1-rho**2)*joint[:,:,1]
            if tag=="calibration":
                cut=np.partition(joint,-15,axis=1)[:,-15,:]
        off=np.repeat([-.12,-.12,.28,.08,.02],list(stats.P["positive_minima"].values()))
        joint[:,:n]+=np.array([ndtri(.18),ndtri(.70)])-ndtri(power.BUDGET)+off[:,None]
        for j,block in enumerate([1,2]):
            h,d=(joint[j]>cut[j]).T
            metrics=[]
            for label,mask in stats.populations(frame):
                group=y[mask]
                rec=stats.compare(group,d[mask],h[mask])
                adjust(rec,group,d[mask],h[mask],(np.arange(n+m)//block)[mask],stats.P)
                metrics.append(dict(scope=label,model="B",analysis="independent_five_rotation",
                                    budget="binding",allowed=m*32//1410,**rec))
            decision=stats.gate(frame,pd.DataFrame(joint[j],columns=["A","B"]),pd.DataFrame(metrics),True)
            rows.append(dict(trial=i,parents_per_host=block,passed=int(decision["pass_for_external_review"]),
                       **{key:int(val) for key,val in decision["checks"].items()}))
    result=pd.DataFrame(rows)
    for key,d in result.groupby("parents_per_host"):
        ci=binomtest(int(d.passed.sum()),len(d)).proportion_ci()
        print(key,len(d),d.passed.mean(),ci)
    return result


if __name__=="__main__":
    csv(Path(sys.argv[1]),run())
