"""Open the previous audit after sealing. Probe the distribution of observations separately."""
from base import *
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score

def inputs():
    for k,v in json.loads((R/"seal.json").read_text()).items():
        if sha(HERE/k)!=v:raise ValueError("Unsealed edit "+k)
    h,x,y,te=dataset()
    h,y=join_labels(h,y,te)
    preds=get_controls(h,te)
    data=pd.read_csv(R/"forecast.csv.gz",float_precision="round_trip")
    for key,a in data.groupby("key"):
        assert np.array_equal(a.object_id,h.index[te])
        preds[key]=a[CL].to_numpy(),a.decision.to_numpy(int)
    return h,y,te,preds

def groups(h,y,te):
    g=h.iloc[te]
    yes=y[te]>=0
    base=g.prior_support.to_numpy()
    valid=g.ok_gr.to_numpy() & yes
    tests={"enrolled":yes,"usable":valid,"matched":valid&base,"extra":valid&~base,
        "dense":valid&g.dense.to_numpy(),"host":valid&g.has_host.to_numpy(),
        "paired_forced":valid&g.ok_force.to_numpy()&g.ok_union.to_numpy(),
        "posterior":valid&g.posterior.to_numpy(),"paired_thin":valid&g.ok_thin.to_numpy(),
        "known_z":valid&g.redshift.gt(0).to_numpy(),"short":valid&g.night_count.le(6).to_numpy(),
        "all_channels":valid&(g.has_host&g.posterior&g.ok_force&g.ok_union&g.redshift.gt(0)).to_numpy()}
    for yr in [2025,2026]:
        for name in ("usable","matched","extra"):
            tests[name+"_"+str(yr)]=tests[name]&g.year.eq(yr).to_numpy()
    return tests

def shift(h,y,te,tests):
    rows=[]
    for cohort in ["original","dated"]:
        for group in ["usable","extra","matched"]:
            j=h[cohort].to_numpy().copy()
            if group!="usable":j &= h.prior_support.eq(group=="matched").to_numpy()
            k=te[tests[group]]
            for c in [-1,0,1,2]:
                a=np.flatnonzero(j & ((y==c) if c>=0 else True))
                b=k[y[k]==c] if c>=0 else k
                for field in ["prior_support","redshift","peak_mag","peak_snr","night_count","gr_balance","pre_span","post_span","cadence","dense","ok_force","has_host","posterior"]:
                    x,z=[h.iloc[ii][field].dropna().to_numpy(float) for ii in (a,b)]
                    sig=np.sqrt((np.var(x)+np.var(z))/2)
                    rows.append(dict(pool=cohort,group=group,truth=CL[c] if c>=0 else "all",
                        variable=field,n_source=len(x),n_later=len(z),mean_source=np.mean(x),mean_later=np.mean(z),
                        median_source=np.median(x),median_later=np.median(z),
                        SMD=(np.mean(x)-np.mean(z))/sig if sig else np.nan,KS=ks_2samp(x,z,method="asymp").statistic))
    pd.DataFrame(rows).to_csv(R/"shift.csv",index=False)

def score():
    h,y,te,preds=inputs()
    tests=groups(h,y,te)
    rows,conf,coverage=[],[],[]
    for key,(p,d) in preds.items():
        assert np.all(np.isnan(p[d<0]))
        for group,j in tests.items():
            good=j&(d>=0)
            if not good.any():continue
            m=metrics(y[te][j],p[j],d[j])
            if m["supported_Ibc"]>0:
                assert np.isclose(average_precision_score(y[te][good]==2,p[good,2]),m["AP"])
            for k in (0,1):
                ix=good&np.isin(y[te],[k,2])
                m["vs_"+CL[k]]=curve(y[te][ix],p[ix,2]/(p[ix,k]+p[ix,2]))[0]
            rows.append(dict(key=key,group=group,**m))
        for sub in ("SN Ib","SN Ic","SN Ic-BL","SN IIb","SN II","SN Ia","SN IIn"):
            for g in ("usable","extra","matched"):
                j=tests[g]&h.subtype.iloc[te].eq(sub).to_numpy()
                conf.append(dict(key=key,subtype=sub,group=g,n=j.sum(),called_Ibc=sum(d[j]==2),
                    called_Ia=sum(d[j]==0),called_II=sum(d[j]==1),abstain=sum(d[j]<0)))
        coverage.append(dict(key=key,roster=len(d),supported=sum(d>=0),outside_taxonomy=sum(y[te]<0),
                      outside_calls=sum((d==2)&(y[te]<0))))
    pd.DataFrame(coverage).to_csv(R/"coverage.csv",index=False)
    pd.DataFrame(conf).to_csv(R/"subtypes.csv",index=False)
    a=pd.DataFrame(rows)
    a.to_csv(R/"metrics.csv",index=False)
    print(a[(a.group.isin(["extra","matched","usable"]))&(a.key.str.endswith("__gr+z")|a.key.isin(["V10","F0"]))][["key","group","Ibc","TP","FP","AP","low","loss"]].round(4).to_string(index=False),flush=True)
    shift(h,y,te,tests)

def estimate(t,a,b,n=1000):
    if len(np.unique(t==2))<2:return []
    rng=np.random.default_rng(SEED)
    def calc(j):
        return np.array(curve(t[j],b[j]))-np.array(curve(t[j],a[j]))
    ix=np.arange(len(t))
    base=calc(ix)
    v=np.array([calc(resample(rng,t,ix)) for _ in range(n)])
    low,high=np.quantile(v,[.025,.975],axis=0)
    return [dict(metric=key,delta=base[k],lower=low[k],upper=high[k]) for k,key in enumerate(("AP","partial","low"))]

def paired():
    h,y,te,preds=inputs()
    tests=groups(h,y,te)
    out=[]
    for kind in ["lgb","extra"]:
        name=lambda arm,feat="gr+z":kind+"__"+arm+"__"+feat
        comparisons=[]
        for target in ["dated","transport","dated_transport","positive_only","dated_natural","undated_sensitivity"]:
            comparisons.append((target,name("original"),name(target),["usable","matched","extra","extra_2026"] if target=="dated" else ["usable","extra"]))
        comparisons.extend([("transport_after_addition",name("dated"),name("dated_transport"),["usable","extra","usable_2026"]),
              ("control_F0","F0",name("dated"),["matched"]),("control_V10","V10",name("dated"),["extra","usable"])])
        for tag,bef,aft,sets in [
            ("nights","gr_matched","thin",["paired_thin","dense","extra"]),
            ("luminosity","gr","gr+lum",["known_z","extra","matched"]),
            ("redshift","gr","gr+z",["known_z","extra","matched","dense"]),
            ("posteriors","gr+z","gr+z+post",["posterior","matched","usable"]),
            ("host","gr+z","gr+z+host",["host","extra","usable"]),
            ("forced_union","gr","union",["paired_forced","extra"]),
            ("rich","gr","gr+z+host+post",["all_channels","dense","usable"])]:
            if tag=="nights":bef,aft=aft,bef
            comparisons.append((tag,name("dated",bef),name("dated",aft),sets))
        for contrast,l,r,sets in comparisons:
            a,d=preds[l]; b,e=preds[r]
            for g in sets:
                j=tests[g]&(d>=0)&(e>=0)
                if contrast in ("luminosity","redshift"):j &= tests["known_z"]
                if contrast=="forced_union":j&=tests["paired_forced"]
                if contrast=="host" and g=="extra":j&=tests["host"]
                t=y[te][j]
                source=curve(t,a[j,2])
                target=curve(t,b[j,2])
                for k,s in enumerate(estimate(t,a[j,2],b[j,2])):
                    out.append(dict(learner=kind,contrast=contrast,group=g,n=sum(j),Ibc=sum(t==2),
                        before=source[k],after=target[k],control=l,variant=r,**s))
        print("Completed paired comparisons",kind,flush=True)
    pd.DataFrame(out).to_csv(R/"paired.csv",index=False)
if __name__=="__main__":
    score()
    paired()
