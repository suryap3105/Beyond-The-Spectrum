"""Descriptive error analysis for the next stage. This script never fits or tunes."""
from common102 import *
from score import groups
from scipy.stats import binomtest

def diagnose():
    verify(R/"seal.json")
    h,x,y,te=data()
    h,y=B.join_labels(h,y,te)
    tests=groups(h,y,te)
    t=y[te]
    rows=[];details=[];intervals=[]
    with np.load(R/"predictions.npz",allow_pickle=False) as a:
        for key in pd.read_csv(R/"arms.csv").key:
            if key.split("__")[1] not in ("base","full"):continue
            p=a[key+"__prob"]
            raw=a[key+"__raw"]
            d=a[key+"__decision"]
            for group in ("usable","matched","extra","extra_2025","extra_2026"):
                m=tests[group]
                j=m&(t==2)
                missed=j&(d!=2)
                assert np.all(d[m]>=0)
                top=np.argmax(p,axis=1)==2
                pair=m&(t!=0)
                v=p[pair,2]/(p[pair,1]+p[pair,2]).clip(1.e-12)
                rows.append(dict(key=key,group=group,n=sum(m),Ibc=sum(j),calls=sum(j&(d==2)),
                    predicted_Ia=sum(j&(d==0)),predicted_II=sum(j&(d==1)),
                    below_cut_top_Ibc=sum(missed&top),below_cut_other_top=sum(missed&~top),
                    outrank_II=sum(j&(p[:,2]>p[:,1])),outrank_Ia=sum(j&(p[:,2]>p[:,0])),
                    II_Ibc_AP=B.curve(t[pair],v)[0],raw_AP=B.curve(t[m],raw[m,2])[0],
                    calibrated_AP=B.curve(t[m],p[m,2])[0],raw_low=B.curve(t[m],raw[m,2])[2],
                    calibrated_low=B.curve(t[m],p[m,2])[2]))
                for name,den in [("recall",j),("FPR",m&~j),("precision",m&(d==2))]:
                    num=int(np.sum(den&(j if name=="precision" else (d==2))))
                    if not den.any():continue
                    ci=binomtest(num,sum(den)).proportion_ci(confidence_level=.95,method="exact")
                    intervals.append(dict(key=key,group=group,metric=name,num=num,n=sum(den),lo=ci.low,hi=ci.high))
                for sub in sorted(set(h.subtype.values[te][j].astype(str))):
                    use=j&(h.subtype.values[te].astype(str)==sub)
                    details.append(dict(key=key,group=group,subtype=sub,Ibc=sum(use),called=sum(use&(d==2)),
                           as_Ia=sum(use&(d==0)),as_II=sum(use&(d==1))))
    pd.DataFrame(rows).to_csv(R/"errors.csv",index=False)
    pd.DataFrame(details).to_csv(R/"subtypes.csv",index=False)
    pd.DataFrame(intervals).to_csv(R/"intervals.csv",index=False)
    print(pd.DataFrame(rows).query('group=="extra"').round(4).to_string(index=False))
    print(pd.DataFrame(intervals).query('group=="extra" and key=="lgb__full"').round(4).to_string(index=False))
if __name__=="__main__":diagnose()
