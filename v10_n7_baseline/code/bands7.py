"""Held-apart YSE contrasts. Pair exposures by time only. No training or bank generation."""
from common7 import *
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(R/"v10_n"))
from physical import evidence,EXT

def pairs(x,y,trigger,limit,binning=True):
    a=x.mjd.values[:,None]-trigger
    b=y.mjd.values[None,:]-trigger
    dt=np.abs(a-b)
    ok=dt<=limit
    if binning:ok&=(np.maximum(0,a)//10==np.maximum(0,b)//10)
    i,j=linear_sum_assignment(np.where(ok,dt,(1+limit)*(1+min(dt.shape))))
    return [(x.iloc[u],y.iloc[v]) for u,v in zip(i,j) if ok[u,v]]

def morph(d,prefix):
    out={prefix+"_n":len(d)}
    if len(d)<2:return out
    t=d.mjd.values
    v=-2.5*np.log10(d.flux.values)
    e=2.5/np.log(10)*d.sigma.values/d.flux.values
    i=np.argmin(v)
    def slope(j,k):return (v[k]-v[j])/(t[k]-t[j])
    if t[-1]-t[i]>=5:
        out[prefix+"_decline"]=slope(i,-1)
        out[prefix+"_decline_se"]=np.hypot(e[i],e[-1])/(t[-1]-t[i])
        out[prefix+"_fade_days"]=t[-1]-t[i]
        choices=np.flatnonzero((t>=t[i]+3)&(t<=t[-1]-3))
        if len(choices):
            j=choices[np.argmin(abs(t[choices]-(t[i]+t[-1])*.5))]
            out[prefix+"_bend"]=slope(j,-1)-slope(i,j)
            a,b=1/(t[j]-t[i]),1/(t[-1]-t[j])
            out[prefix+"_bend_se"]=np.linalg.norm([a*e[i],(a+b)*e[j],b*e[-1]])
    return out

def measured(u,r):
    ok=u[u.flux>=3*u.sigma]
    red=ok[ok.band.eq("Y")]
    ir=ok[ok.band.eq("i")]
    xy=pairs(red,ir,r.trigger,1.,False)
    out=dict(**morph(red,"r"),**morph(ir,"i"),ri_n=len(xy))
    c=sorted([((x.mjd+y.mjd)/2,-2.5*np.log10(x.flux/y.flux)-(EXT[1]-EXT[4])*r.ebv,
               2.5/np.log(10)*np.hypot(x.sigma/x.flux,y.sigma/y.flux)) for x,y in xy])
    if c:
        t,v,e=np.array(c).T
        out.update(ri=v[0],ri_se=e[0],ri_day=t[0]-r.trigger)
        if t[-1]-t[0]>=3:
            out.update(ri_rate=(v[-1]-v[0])/(t[-1]-t[0]),ri_rate_se=np.hypot(e[0],e[-1])/(t[-1]-t[0]))
    return out

def score(bank,d,r):
    a=np.c_[d.mjd,d.band.map("XYgriz".index),d.flux,d.sigma]
    e=evidence(bank,a,[],r.ebv,r.trigger)[:3]
    return np.array([e[2]-e[1],e[2]-np.logaddexp(e[0],e[1])])

def stats(y,v,w):
    # Sum weights per distinct score so tied observations share one PR step.
    rank=np.unique(-v,return_inverse=True)[1]
    counts=np.eye(rank.max()+1)[rank]
    p=(w*y)@counts
    n=(w*~y)@counts
    tp=p.cumsum(1)
    fp=n.cumsum(1)
    ap=(p*tp/np.maximum(tp+fp,1)).sum(1)/y.sum()
    auc=((tp-.5*p)*n).sum(1)/(y.sum()*(~y).sum())
    np.testing.assert_allclose([ap[0],auc[0]],[average_precision_score(y,v),roc_auc_score(y,v)])
    return dict(AP=ap,AUC=auc)

def contrast(d,task,groups,field,subset):
    q=d[d.group.isin(groups)]
    y=q.truth.eq("Ibc").to_numpy()
    assert q.parent.is_unique and y.any() and (~y).any()
    w=np.ones((2001,len(y)))
    rng=np.random.default_rng(7108)
    for mask in [y,~y]:
        n=mask.sum()
        w[1:,mask]=rng.multinomial(n,np.full(n,1/n),2000)
    scores={k:stats(y,q[k+"_"+field].values,w) for k in ["core","extra_gr","extra_i"]}
    for l,r in [("core","extra_gr"),("core","extra_i"),("extra_gr","extra_i")]:
        row=dict(task=task,sample=subset,control=l,test=r,positive=y.sum(),negative=(~y).sum())
        for key in ["AP","AUC"]:
            a,b=scores[l][key],scores[r][key]
            row.update({key+"_control":a[0],key+"_test":b[0],key+"_delta":b[0]-a[0],
                        key+"_low":np.quantile((b-a)[1:],.025),key+"_high":np.quantile((b-a)[1:],.975)})
        for tag in (l,r):
            calls=ranked(q[tag+"_"+field].values,y,"binding")
            row[tag+"_TP"]=int((calls&y).sum())
            row[tag+"_FP"]=int((calls&~y).sum())
        yield row

def run():
    check(O/"evaluation_lock.json")
    z=read(V/"yse.csv")
    data=pd.read_csv(V/"yse_phot.csv.gz")
    eligible=set(pd.read_csv(V/"yse_template_scores.csv").parent)
    old=pd.read_csv(V/"response_scores.csv").set_index(["parent","arm"])
    bank=np.load(R/"v10_n/results/bank.npz")["flux"].transpose(1,2,0).copy()
    assert not data.duplicated().any()
    prior=pd.read_csv(V/"response_ablation.csv").query("task=='envelope'").set_index("bands")
    intervals=pd.read_csv(V/"band_intervals.csv").query("task=='envelope'").set_index("before")
    for arm,expected in [("XY",[.338,.372,.034,-.017,.105]),("XYgr",[.361,.405,.044,-.004,.114])]:
        r0=intervals.loc[arm]
        assert r0.after==arm+"i"
        np.testing.assert_allclose([prior.at[arm,"AP"],prior.at[r0.after,"AP"],r0.AP_delta,r0.lower,r0.upper],expected,atol=.0005)
    features=[];assign=[]
    for oid,g in data.groupby("parent"):
        if oid not in eligible:continue
        r=z.loc[oid]
        group=("ordinary" if r.subtype in ["SN Ib","SN Ic"] else "other_Ibc") if r.truth=="Ibc" else (
            "II" if r.truth=="II" else ("Ia" if r.subtype=="SN Ia-norm" else "peculiar_Ia"))
        if group=="peculiar_Ia":
            assert r.truth=="Ia" and r.subtype in ["SN Ia-91T-like","SN Ia-91bg-like","SN Ia-CSM","SN Ia-SC"]
        u=g[g.mjd.between(r.trigger-1.e-6,r.trigger+90)].sort_values("mjd")
        core=u[u.band.isin(["X","Y"])]
        match=pairs(u[u.band.isin(["g","r"])],u[u.band=="i"],r.trigger,2.)
        for l,h in match:
            assign.append(dict(parent=oid,gr_index=l.name,i_index=h.name,gr_band=l.band,
                 gr_day=l.mjd-r.trigger,i_day=h.mjd-r.trigger,abs_days=abs(h.mjd-l.mjd),
                 gr_sigma=l.sigma,i_sigma=h.sigma))
        row=dict(parent=oid,truth=r.truth,subtype=r.subtype,group=group,trigger=r.trigger,
                 n_core=len(core),matched=len(match),**measured(u,r))
        for j,name in enumerate(["core","extra_gr","extra_i"]):
            ix=core.index.tolist()+([pair[j-1].name for pair in match] if j else [])
            d=u[u.index.isin(ix)]
            assert len(d)==len(core)+(len(match) if j else 0)
            if j==2:row.update({"matched_"+k:v for k,v in measured(d,r).items()})
            vals=score(bank,d,r)
            if not j:
                np.testing.assert_allclose(vals,old.loc[(oid,"XY"),["envelope","Ibc"]].to_numpy(),atol=1.e-6)
            row[name+"_envelope"],row[name+"_Ibc"]=vals
        features.append(row)
    d=pd.DataFrame(features)
    assert set(d.parent)==eligible and len(d)==202
    a=pd.DataFrame(assign)
    assert a.i_index.is_unique and a.gr_index.is_unique and a.abs_days.max()<=2
    tasks=[("Ibc vs II",["ordinary","other_Ibc","II"],"envelope"),
           ("ordinary vs II",["ordinary","II"],"envelope"),
           ("ordinary vs peculiar Ia",["ordinary","peculiar_Ia"],"Ibc"),
           ("Ibc vs all",list(d.group.unique()),"Ibc")]
    results=[];univariate=[]
    for task,groups,field in tasks:
        for sample,q in [("all",d),("two_pairs",d[d.matched.ge(2)])]:
            results.extend(contrast(q,task,groups,field,sample))
        for sample,prefix in [("matched","matched_"),("all","")]:
            for name in ["ri","ri_rate","i_decline","i_bend","r_decline","r_bend"]:
                key=prefix+name
                q=d[d.group.isin(groups)&d[key].notna()]
                y=q.truth.eq("Ibc").to_numpy()
                auc=lo=hi=np.nan
                if y.any() and (~y).any():
                    w=np.ones((2001,len(y)))
                    rng=np.random.default_rng(7108)
                    for mask in [y,~y]:
                        n=mask.sum()
                        w[1:,mask]=rng.multinomial(n,np.full(n,1/n),2000)
                    vec=stats(y,q[key].to_numpy(),w)["AUC"]
                    auc=vec[0]
                    lo,hi=np.quantile(vec[1:],[.025,.975])
                univariate.append(dict(task=task,sample=sample,feature=name,positive=y.sum(),negative=(~y).sum(),
                    positive_median=q.loc[y,key].median(),negative_median=q.loc[~y,key].median(),
                    AUC_higher_for_Ibc=auc,AUC_low=lo,AUC_high=hi))
    m=pd.DataFrame(results)
    un=pd.DataFrame(univariate)
    save(d,"band_parents.csv");save(a,"band_pairs.csv")
    save(m,"band_comparison.csv");save(un,"band_features.csv")
    lines=["# Matched red-band experiment","",
        "YSE DR1 is a separate historical diagnostic. All arms use the frozen template bank and the same ZTF g/r trigger and core through day 90. We maximize one-to-one matches of PS1 g/r and i, then minimize total time difference within two days and the same ten-day trigger bin. Flux, class and uncertainty play no role in assignment. Both arms add one exposure per pair. Photometric depth and exact times can still differ.",
        "",f"Across {len(d)} parents there are {len(a)} pairs with median absolute separation {a.abs_days.median():.3f} d and maximum {a.abs_days.max():.3f} d. {sum(d.matched==0)} parents with no matches have the same core score in all arms. {sum(d.matched>=2)} have at least two pairs. Every recomputed core score agrees with its archived value.",
        "","## Extra i versus the same number of additional g/r observations","",
        "| Task | Sample | Positive / negative | AUC g/r → i | AP core | AP g/r → i | AP change, 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for t in m[m.control.eq("extra_gr")].itertuples():
        core=m[(m.task==t.task)&(m["sample"]==t.sample)&(m.control=="core")].iloc[0].AP_control
        lines.append(f"| {t.task} | {t.sample} | {t.positive}/{t.negative} | {t.AUC_control:.3f} → {t.AUC_test:.3f} | {core:.3f} | {t.AP_control:.3f} → {t.AP_test:.3f} | {t.AP_delta:+.3f} [{t.AP_low:+.3f}, {t.AP_high:+.3f}] |")
    lines+=["","The envelope score compares Ibc to II. The Ibc score contrasts Ibc with both alternatives for the remaining tasks. Intervals use 2,000 paired stratified parent resamples, conditional on these data and frozen scores. The ordinary comparison uses SN Ib and SN Ic only. Peculiar Ia includes 91T-like, 91bg-like, Ia-SC and Ia-CSM. These small exploratory contrasts do not establish generalization.",
            "","In the earlier unmatched envelope analysis, XY → XYi gave AP 0.338 → 0.372, a change of +0.034 [−0.017, +0.105]. The +0.044 [−0.004, +0.114] change belonged to XYgr → XYgri, AP 0.361 → 0.405. Both increased the number of observations.",
            "","## Directly measured features","",
            "The table uses the core plus matched i exposures only, with stratified parent intervals. The feature CSV also includes the following full-window sensitivity.","",
            "These univariate checks use all available measurements in the window, separate from the count-controlled test. First extinction-corrected r−i uses a ZTF r and PS1 i pair within one day. Evolution requires two distinct pairs at least three days apart. Decline uses the sampled brightest point to the last detection at least five days later. Bend measures the late minus early slope with an intermediate detection at least three days from both ends. Slopes use observer-frame magnitudes per day. All fluxes here exceed or equal three times their errors. The standard errors condition on the chosen epochs. No interpolation fills gaps.",
            "","| Task | Feature | Measured positive / negative | AUC if larger predicts Ibc |","|---|---|---:|---:|"]
    for t in un[un.task.str.startswith("ordinary") & un["sample"].eq("matched")].itertuples():
        auc=f"{t.AUC_higher_for_Ibc:.3f} [{t.AUC_low:.3f}, {t.AUC_high:.3f}]" if np.isfinite(t.AUC_higher_for_Ibc) else "unavailable"
        lines.append(f"| {t.task} | {t.feature} | {t.positive}/{t.negative} | {auc} |")
    lines+=["","AUC below 0.5 indicates the opposite ordering on the supported subset. Missing support changes the parent set. These diagnostics cannot isolate a physical effect or justify adding a feature to H.",
            "","[Exposure assignments](band_pairs.csv) · [Parent scores and measurements](band_parents.csv) · [All contrasts](band_comparison.csv) · [Feature contrasts](band_features.csv)"]
    note("\n".join(lines),"band_report.md")
    print("\n".join(lines[:18]))
    seal("band_lock",[O/"evaluation_lock.json",W/"bands7.py",*(O/f"band_{k}" for k in ["report.md","parents.csv","pairs.csv","comparison.csv","features.csv"])])
if __name__=="__main__":run()
