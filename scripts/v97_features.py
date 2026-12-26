"""Construct native filter, phase and representation-specific measurements."""
from itertools import combinations
from functools import lru_cache
import numpy as np
import pandas as pd
from astropy.cosmology import Planck18
from v96_photometry import nightly, K
from v97_common import OUT, SYSTEM, BANDS, RED, cohort, need, save
from v97_likelihood import fit_curve

PHASES=(-15,-10,-5,0,5,10,15,20,30,45,60)
@lru_cache(maxsize=10000)
def modulus(z): return float(Planck18.distmod(z).value)

def interpolate(t,f,e,target):
    """Linear interpolation inside observed support with a local time-gradient error term."""
    i=np.argmin(abs(t-target))
    if abs(t[i]-target)<=.5: return f[i],e[i],0.,t[i]
    j=np.searchsorted(t,target)
    if j==0 or j==len(t) or t[j]-t[j-1]>12: return None
    dt=t[j]-t[j-1]; a=(target-t[j-1])/dt
    slope=(f[j]-f[j-1])/dt
    return (1-a)*f[j-1]+a*f[j],np.hypot((1-a)*e[j-1],a*e[j]),slope,np.nan

def width_bound(t,f,e,i):
    """Observed span above half the sampled peak under the single-excursion assumption."""
    up=f-e>(f[i]+e[i])/2
    if not up[i]: return np.nan
    l=r=i
    while l>0 and up[l-1] and t[l]-t[l-1]<=12: l-=1
    while r<len(t)-1 and up[r+1] and t[r+1]-t[r]<=12: r+=1
    return t[r]-t[l] if r>l else np.nan

def extract(row,frame):
    sys=SYSTEM[row.survey]; red=RED[sys]
    p=frame[frame.band.isin(list(BANDS[sys]))].drop_duplicates(["band","mjd","flux","error"])
    curves=nightly(p); rows={}
    z=row.redshift; known=np.isfinite(z) and z>0; stretch=1+z if known else 1.
    frame_name="rest" if known else "observer"
    def put(b,group,kind,name,v,e=0.,level=4):
        if np.isfinite(v) and np.isfinite(e) and e>=0:
            rows[(b,group,kind,name)]=(float(v),float(e),level)
    ts={}; post={}; anchor=None
    origin=min((c[0].min() for c in curves.values()),default=0.)
    for b,(t,f,e) in curves.items():
        t=(t-origin)/stretch
        ts[b]=(t,f,e)
        fit=fit_curve(t,f,e)
        post[b]=fit
        snr=float(np.max(f/e))
        for name,value in [("nights",len(f)),("best_snr",snr),("span",np.ptp(t)),("median_error",np.median(e)),("gap",np.max(np.diff(t)) if len(t)>1 else 0)]:
            put(b,"quality","direct",name,value,level=1)
        i=np.argmax(f/e)
        if fit["logbf"]>0:
            level=3 if fit["logbf"]>=3 and fit["mid_err"]<=12 else 2
            put(b,"brightness","posterior","amplitude",fit["amp"],fit["amp_err"],level)
            put(b,"signed","posterior","log_bayes_factor",fit["logbf"],level=level)
            put(b,"reliability","posterior","residual",fit["residual"],level=1)
            if known and np.isfinite(getattr(row,"zerr",np.nan)) and row.zerr>=0:
                k={"g":3.61,"r":2.59,"i":1.91,"z":1.50}.get(b,0)
                ext=getattr(row,"A_"+b,np.nan) if sys=="ATLAS" else k*getattr(row,"MWEBV",np.nan)
                if np.isfinite(ext):
                    dz=(modulus(z+row.zerr)-modulus(max(z*.05,z-row.zerr)))/2
                    se=getattr(row,"ebverr",np.nan)
                    put(b,"brightness","posterior","distance_scaled_mag",27.5-2.5*np.log10(fit["amp"])-modulus(z)-ext,np.hypot(np.hypot(K*fit["amp_err"]/fit["amp"],dz),k*se if np.isfinite(se) else 0),level)
            if level==3 and len(t)>=3:
                for name in ("rise","fall","width","asym","slope_pre","slope_post"):
                    group={"rise":"rise","fall":"decline","slope_pre":"rise","slope_post":"decline"}.get(name,"width")
                    put(b,group,"posterior",frame_name+"_"+name,*fit[name],level)
                put(b,"timing","posterior",frame_name+"_peak_from_first",fit["mid"],fit["mid_err"],level)
                for k,name in enumerate(("single","plateau","double","shoulder")):
                    prob=np.clip(fit["kinds"][k],0.,1.)
                    put(b,"morphology","posterior",name,prob,np.sqrt(prob*(1-prob)),level)
        if snr>=3:
            put(b,"brightness","direct","brightest_sample_flux",f[i],e[i])
            put(b,"brightness","direct","sample_mag",27.5-2.5*np.log10(f[i]),K*e[i]/f[i])
            put(b,"width","censored",frame_name+"_sample_half_span_lower",width_bound(t,f,e,i),level=2)
        if len(t)>1:
            delta=np.diff(t); good=(delta>0)&(delta<=12)
            for tag,mask in [("pre",t[1:]<=t[i]),("post",t[:-1]>=t[i])]:
                use=good&mask
                if use.any():
                    slopes=np.diff(f)[use]/delta[use]
                    er=np.hypot(e[:-1],e[1:])[use]/delta[use]
                    j=np.argsort(slopes)[len(slopes)//2]
                    put(b,"rise" if tag=="pre" else "decline","direct",frame_name+"_"+tag+"_slope",slopes[j],er[j],2)
            if good.any():
                co=np.zeros(len(t)); co[:-1]+=delta*good/2;co[1:]+=delta*good/2
                put(b,"integral","direct",frame_name+"_covered_area",co@f,np.linalg.norm(co*e),2)
        if len(t)>2 and snr>=3:
            inds=np.flatnonzero((t<t[i])&(f+e<.25*(f[i]-e[i])))
            if len(inds): put(b,"rise","censored",frame_name+"_quarter_to_sample_peak_upper",t[i]-t[inds[-1]],level=2)
    anchors=[b for b in post if post[b]["logbf"]>0 and post[b]["mid_err"]<=12]
    if anchors:
        anchor=red if red in anchors else max(anchors,key=lambda b:post[b]["logbf"])
        m=post[anchor]["mid"]; clock=post[anchor]["mid_err"]
        for a,b in combinations(BANDS[sys],2):
            if a not in ts or b not in ts: continue
            band=a+"-"+b; previous=[]
            if a in anchors and b in anchors:
                put(band,"timing","posterior",frame_name+"_peak_lag",post[a]["mid"]-post[b]["mid"],np.hypot(post[a]["mid_err"],post[b]["mid_err"]),3)
            for day in PHASES:
                col=[interpolate(*ts[v],m+day) for v in (a,b)]
                if any(x is None or x[0]<=0 or x[0]<2*x[1] for x in col): continue
                x,y=col
                val=-2.5*np.log10(x[0]/y[0])
                err=K*np.sqrt((x[1]/x[0])**2+(y[1]/y[0])**2+(clock*(x[2]/x[0]-y[2]/y[0]))**2)
                direct=np.isfinite(x[3]+y[3]) and abs(x[3]-y[3])<=.5
                kind="direct" if direct else "interpolated"
                put(band,"colour",kind,frame_name+"_day"+str(day),val,err,4 if direct else 2)
                if len(previous):
                    d,v,se=previous[-1]
                    put(band,"colour",kind,frame_name+"_gradient"+str(day),(val-v)/(day-d),np.hypot(err,se)/(day-d),2)
                if len(previous)>=2:
                    d0,v0,e0=previous[-2];d1,v1,e1=previous[-1]
                    co=np.array([1/(d1-d0),-1/(d1-d0)-1/(day-d1),1/(day-d1)])*2/(day-d0)
                    put(band,"colour",kind,frame_name+"_curvature"+str(day),co@[v0,v1,val],np.linalg.norm(co*[e0,e1,err]),2)
                previous.append((day,val,err))
    return rows

def build():
    need("audit_verified.json")
    h,p=cohort()
    groups=dict(tuple(p.groupby("object_id")))
    for survey,hs in h.groupby("survey"):
        name="features_"+survey+".csv.gz"
        if (OUT/name).exists(): continue
        records=[]
        for oid,row in hs.iterrows():
            for key,estimate in extract(row,groups[oid]).items(): records.append((oid,*key,*estimate))
        save(pd.DataFrame(records,columns="object_id band group kind name value error level".split()),name)
        print(survey,len(records),flush=True)

if __name__=="__main__": build()
