"""Planning scenarios. No qualification stream, observed outcomes or fitted efficacy."""
from design import *
import sys
from scipy.stats import poisson,nbinom,norm

V2=ROOT.parent/"observation_aware_v02"
LABELS=["SN Ib","SN Ic","SN Ic-BL","SN Ibn","SN Ib/c"]


def mix():
    q=pd.read_csv(V2/"public/bts_quality.csv",usecols=["type","peakt","peakmag","ZTFID"])
    day=q.peakt+57999.5
    assert day.lt(61375).all() and q.ZTFID.is_unique
    year=pd.to_datetime(day,unit="D",origin="1858-11-17").dt.year
    periods={"2019_24":year.between(2019,2024),"2025":year==2025,"2026_partial":year==2026,
             "2019_25_legacy_proxy":year.between(2019,2025)}
    for period,mask in periods.items():
        yield period,q.loc[mask & q.peakmag.lt(18.5),"type"].value_counts().reindex(LABELS,fill_value=0).to_numpy()


def probability_at(n,counts,minimum,posterior):
    if n<100:return 0.
    index=np.arange(n+1)
    floors=np.array([30,30,15,10,minimum])
    if posterior:
        shape=counts+.5
        p=shape.sum()/(shape.sum()+n)
        parts=nbinom.pmf(index,shape[:,None],p)
        total=nbinom.pmf(n,shape.sum(),p)
    else:
        parts=poisson.pmf(index,n*counts[:,None]/counts.sum())
        total=poisson.pmf(n,n)
    parts[index[None,:]<floors[:,None]]=0.
    result=np.array([1.])
    for part in parts:result=np.convolve(result,part)[:n+1]
    value=result[n]/total
    assert 0<=value<=1.000000001
    return min(1.,value)


def plans():
    rows=[]
    for period,counts in [("protocol",np.array([30,30,15,10,15])),*mix()]:
        for posterior in ([False] if period=="protocol" else [False,True]):
            for n in [100,120,150,180,220,300,500,750,1000]:
                for minimum in [15,0]:
                    rows.append(dict(period=period,**dict(zip(POSITIVES,counts)),positive_n=n,
                                     historical_uncertainty=posterior,unspecified_minimum=minimum,
                                     floor_probability=probability_at(n,counts,minimum,posterior)))
    return pd.DataFrame(rows)


def stress():
    rows=[]
    # Probability-integral-transform margins, under hypothetical Gaussian dependence.
    # A fixed +0.25 location change deliberately violates calibration stationarity.
    for n,b in [(1500,1),(1500,2),(1500,3),(1500,5),(1500,10),(1500,20),(6000,20),(12000,20)]:
        record=plan(n,0,b)
        r=np.random.default_rng(102300+n+b)
        for rho in ([0.] if b==1 else [.6,1.]):
            results=[]
            for _ in range(40):
                values=np.sqrt(rho)*np.repeat(r.standard_normal((50,n//b)),b,axis=1)+np.sqrt(1-rho)*r.standard_normal((50,n))
                k=record["rank"]
                old=(n+1)//100
                ranks=sorted(set([old,k or old]))
                work=np.partition(values,[-i for i in ranks],axis=1)
                results.append(np.stack([work[:,-old],work[:,-(k or old)]],axis=1))
            cuts=np.concatenate(results)
            for shift in [0.,.25]:
                rates=norm.sf(cuts-shift)
                rows.append(dict(**record,rho=rho,location_shift=shift,trials=len(rates),
                    legacy_risk_over_ceiling=(rates[:,0]>LIMIT).mean(),
                    draft_risk_over_ceiling=(rates[:,1]>LIMIT).mean() if k else np.nan,
                    draft_mean_risk=rates[:,1].mean() if k else np.nan))
    return pd.DataFrame(rows)


def fixture():
    def sample(prefix,np_,nn,block):
        pos=np.resize(POSITIVES,np_)
        neg=np.resize(P["negative_types"],nn)
        idx=np.arange(np_+nn)
        return pd.DataFrame(dict(parent=[prefix+str(i) for i in idx],host=[prefix+str(i//block) for i in idx],
                   host_verified=True,regime="fixed_example",subtype=np.r_[pos,neg],H=np.zeros(len(idx)),B=np.zeros(len(idx))))
    cal=sample("cal",1,1500,1)
    test=sample("eval",200,2200,1)
    test.loc[:199,"B"]=1.
    test.loc[:19,"H"]=1.
    return cal,test


def run(folder):
    a=plans()
    b=stress()
    c=pd.DataFrame(plan(n-u,u,block) for n in [1500,3000,6000,12000]
                   for u in [0,1,2,5,10,20,50] for block in [1,2,5,10,20])
    guards=[]
    for block in [1,2,5,10,20]:
        for u in [0,1,2,5,20]:
            cal,q=fixture()
            q.host=["g"+str(i//block) for i in range(len(q))]
            if u:q.loc[q.index[-u:],"host_verified"]=False
            r=evaluate(cal,q)
            guards.append(dict(host_size=block,unresolved=u,effective_max=r["negative_block"],status=r["status"],
                         FPR_upper=r["FPR"][1],sensitivity_lower=r["sensitivity"][0],
                         standardized_precision_lower=r["standardized_precision"][0],
                         overall_gain_lower=r["overall"]["lower"],ordinary_gain_lower=r["ordinary"]["lower"]))
    folder.mkdir()
    for name,data in [("floors",a),("calibration_stress",b),("ranks",c),("qualification",pd.DataFrame(guards))]:
        data.to_csv(folder/(name+".csv"),index=False,mode="x",lineterminator="\n",float_format="%.15g")
    print(a.query("positive_n==180 and historical_uncertainty==False").to_string(index=False))
    print(c.query("n==1500 and unknown==0").to_string(index=False))

if __name__=="__main__":run(Path(sys.argv[1]))
