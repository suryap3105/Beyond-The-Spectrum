"""Support only. Do not create training features, fit a model or choose a variant."""
from base import *
from capacity import support,show
S=C["support"]

def band(t,m):
    require(len(t)>0 and np.all(np.diff(t)>0) and np.isfinite(m).all(),"Invalid dates")
    j=int(np.argmin(m))
    rise=j>=S["minimum_side_times"] and t[j]-t[0]>=S["slope_minimum_days"]
    decline=len(t)-j-1>=S["minimum_side_times"] and t[-1]-t[j]>=S["slope_minimum_days"]
    outside=m>m[j]+S["threshold_mag"]
    duration=outside[:j].any() and outside[j+1:].any()
    return dict(epochs=len(t),basic=len(t)>=2,rise=bool(rise),decline=bool(decline),slopes=bool(rise and decline),
                duration=bool(duration),shape=bool(rise and decline and duration)),t[j]

def opportunities(d):
    w=d.groupby(["parent","band","mjd"],sort=True).magpsf.median().reset_index()
    data={}
    for (parent,key),f in w.groupby(["parent","band"]):
        name="gr"[int(key)]
        times=f.mjd.to_numpy()
        result,peak=band(times,f.magpsf.to_numpy())
        obj=data.setdefault(parent,{})
        obj.update({name+"_"+k:v for k,v in result.items()})
        if key==0:obj["times"]=times
        else:
            diff=np.abs(obj.pop("times")-peak)
            obj["color"]=float(diff.min())<=S["color_maximum_days"]
    a=pd.DataFrame.from_dict(data,orient="index").rename_axis("parent")
    require(not a.isna().any().any(),"Missing band")
    for k in ("basic","rise","decline","slopes","duration","shape"):a["both_"+k]=a["g_"+k]&a["r_"+k]
    a["complete_shape"]=a.both_shape&a.color
    return a

def execute(out):
    t,full,m=development()
    a=opportunities(visits())
    require(t.index.equals(a.index),"Population mismatch")
    a=a.join(t[["fold","family","y","unmatched_exact","bands","g_status","r_status"]])
    for b in "gr":
        require((a[b+"_epochs"]<7).eq(a[b+"_status"].eq("few_epochs")).all(),"Epoch mismatch")
    save(out,"support_by_parent",a.reset_index())
    features=[key for key in a if a[key].dtype==bool and key!="unmatched_exact"]
    data=[];dist=[]
    for pop,z in (*scopes(full,m),("diagnostic",t[t.fold.eq(2019)])):
        z=a.loc[z.index]
        for fold,g in [("all",z),*z.groupby("fold")]:
            for label,q in support(g):
                for family,h in [("all",q),*q.groupby("family")]:
                    if not len(h):continue
                    summary=dict(population=pop,fold=fold,status=label,family=family,N=len(h),Ibc=int(h.y.sum()))
                    for name in features:
                        count=int(h[name].sum())
                        data.append(dict(**summary,measure=name,available=count,Ibc_available=int(h.loc[h[name],"y"].sum()),
                            pct=show(count,len(h)),below_half=count*2<len(h),fragile=count<5))
                    if family=="all":
                        for b in "gr":
                            for k,part in h.groupby(b+"_epochs"):
                                dist.append(dict(**summary,band=b,distinct_epochs=k,parents=len(part),positives=int(part.y.sum()),pct=show(len(part),len(h))))
    save(out,"support",data);save(out,"epoch_distribution",dist)
    report=pd.DataFrame(data)
    p=report.query("population=='matched' and fold=='all' and family=='all' and status in ['failed','neither','one'] and measure in ['g_basic','r_basic','g_slopes','r_slopes','both_slopes','both_duration','color','complete_shape']")
    print(p[["status","N","Ibc","measure","available","Ibc_available","pct"]].to_string(index=False))

if __name__=="__main__":
    with run("feasibility") as out:execute(out)
