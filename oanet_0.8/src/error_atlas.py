"""Post-run diagnostic atlas from cached errors. No model imports or survey access."""
from heldout_tables import predictions
from common import *
from metrics import prop
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def create(z,v,pdf):
    z=z.copy()
    z["error"]=np.select([z.final_call&z.y.eq(0),~z.final_call&z.y.eq(1)],["false call","miss"],default="correct")
    errors=z[z.error.ne("correct")].sort_values(["error","type","parent"])
    if set(errors.parent)!=set(v.parent):raise ValueError("Cached errors do not align")
    summary=[]
    for (label,group),s in z.groupby(["family","error"]):
        summary.append(dict(family=label,status=group,N=len(s),median_points=s.n.median(),
            median_peak_mag=s.peak_mag.median(),median_span=s.span.median(),median_redshift=s.redshift.median() if s.redshift.notna().any() else np.nan,
            known_redshifts=s.redshift.notna().sum()))
    types=[]
    for (family,label),s in z.groupby(["family","type"]):
        calls=int(s.final_call.sum())
        types.append(dict(family=family,subtype=label,n=len(s),calls=calls,
            interpretation="recall" if family=="Ibc" else "false positive fraction",fraction=prop(calls,len(s)),
            fragile=len(s)<5 or calls<5))
    plt.rcParams.update({"pdf.fonttype":42,"font.size":8,"axes.spines.top":False,"axes.spines.right":False})
    with PdfPages(pdf,metadata={"CreationDate":None,"ModDate":None,"Author":"Surya"}) as book:
        for start in range(0,max(1,len(errors)),6):
            fig,ax=plt.subplots(3,2,figsize=(8.27,11.69),layout="constrained")
            fig.suptitle("OANet 0.8  /  Final decision errors",fontsize=14)
            axes=list(ax.flat)
            for a in axes:a.set_visible(False)
            if errors.empty:fig.text(.5,.5,"No decision errors",ha="center")
            for a,row in zip(axes,errors.iloc[start:start+6].itertuples()):
                a.set_visible(True)
                t=v[v.parent==row.parent]
                for band,col,marker in [(0,"#0072B2","o"),(1,"#D55E00","^")]:
                    b=t[t.band.eq(band)]
                    a.errorbar(b.mjd-row.trigger,b.flux,yerr=b.sigma,fmt=marker,color=col,alpha=.88,
                         ms=3,elinewidth=.75,label="gr"[band])
                a.set_title(f"{row.parent}   /   {row.type}   /   {row.error}\nP(Ibc) = {row.final_prob:.3f}    ·    {row.n} visits",loc="left",fontsize=9)
                a.set(xlabel="Days since first retained detection",ylabel="Flux (zero point 27.5)")
                a.grid(alpha=.2)
                a.legend(frameon=False,ncol=2,fontsize=8)
            book.savefig(fig)
            plt.close(fig)
    return errors,pd.DataFrame(summary),pd.DataFrame(types)
if __name__=="__main__":
    with run(7,"7.3","configs/recall_candidate.json"):
        z=predictions()
        v=pd.read_parquet("runs/G7/error_visits.parquet")
        e,s,t=create(z,v,"figures/final_errors.pdf")
        save(e,"decision_errors.csv")
        save(s,"error_groups.csv")
        save(t,"subtype_calls.csv")
        print(s.to_string(index=False),t[t.family.eq("Ibc")].to_string(index=False),sep="\n")
