"""The only later-label join in V10.5. Historical decisions and forecasts must already be locked."""
from base105 import *
from score import groups
from score103 import stats
from prospective import evaluate
import cal103,base104
def archived(h,te):
    previous=B.get_controls(h,te)
    a={k:previous[k] for k in ("F0","V10")}
    t=pd.read_csv(B.R/"forecast.csv.gz",float_precision="round_trip")
    for fam in D["families"]:
        for label in ["dated__gr","original__gr+z","dated__gr+z"]:
            name=fam+"__"+label
            q=t[t.key==name]
            assert np.array_equal(q.object_id,h.index[te])
            a["V101_"+name]=q[B.CL].values,q.decision.to_numpy(int)
    with np.load(C.R/"predictions.npz",allow_pickle=False) as s:
        assert np.array_equal(s["later"],h.index[te])
        for fam in D["families"]:
            for v in ("base","full"):
                name=fam+"__"+v
                a["V102_"+name]=s[name+"__prob"],s[name+"__decision"]
    for root in [V.R,A.R]:
        with np.load(root/("forecast.npz" if root==V.R else "predictions.npz"),allow_pickle=False) as s:
            assert np.array_equal(s["ids"][-len(te):],h.index[te])
            keys=list(s["keys"]);p=s["p"];d=s["d"]
            for fam in D["families"]:
                if root==V.R:
                    parts=[("V103_"+fam+"_pool",cal103.key(fam)),("V103_"+fam+"_split",cal103.candidate(fam))]
                else:
                    parts=[("V104_"+fam+"_"+v+"_"+arch,A.policy(fam,arch,view=v)) for v in ("blind","base","full") for arch in ("soft","hard","direct")]
                for label,k in parts:
                    i=keys.index(k)
                    a[label]=p[i,-len(te):],d[i,-len(te):]
    return a
def main():
    locked(R/"plan.json");locked(R/"seal.json")
    decision=json.loads((DEV/"selection.json").read_text())
    h,x,y,tr,te,f,s=layout()
    assert (y[te]<0).all()
    with np.load(DEV/"forecasts.npz",allow_pickle=False) as a:
        assert np.array_equal(a["ids"],h.index[te])
        retained={"V105_"+name:(p,d) for name,p,d in zip(a["keys"],a["p"],a["d"])}
    h,y=B.join_labels(h,y,te)
    t=y[te]
    tests=groups(h,y,te)
    tests={k:tests[k] for k in ["enrolled","usable","matched","extra","extra_2025","extra_2026","usable_2025","usable_2026","host","dense","short"]}
    tests.update(sparse=tests["usable"]&~h.Q_D.values[te],well=tests["usable"]&h.Q_D.values[te])
    pred=archived(h,te)
    pred.update(retained)
    a,s0=pred["F0"]
    assert np.array_equal((s0>=0)&tests["usable"],tests["matched"])
    for name,(p,d) in list(pred.items()):
        if name!="F0":
            pred["F0_then_"+name]=np.where(s0[:,None]>=0,a,p),np.where(s0>=0,s0,d)
    rows=[];gates=[];subs=[];common=[]
    for name,(p,d) in pred.items():
        assert np.isnan(p[d<0]).all() and np.allclose(p[d>=0].sum(1),1.)
        for group,j in tests.items():
            if not (j&(d>=0)).any():continue
            met=stats(t[j],p[j],d[j])[0]
            scores=evaluate(met)
            rows.append(dict(key=name,group=group,gates=sum(scores.values()),**met))
            if group in ("matched","enrolled"):
                for metric,passed in scores.items():
                    gates.append(dict(key=name,group=group,metric=metric,value=met[metric],passed=passed))
            if group in ("matched","extra","enrolled"):
                labels=h.subtype.values[te]
                for typ in ["SN Ib","SN Ic","SN Ic-BL","SN Ib/c","SN Ibn","SN IIb"]:
                    u=j&(labels==typ)
                    if u.any():subs.append(dict(key=name,group=group,subtype=typ,n=sum(u),Ia=sum(u&(d==0)),
                              II=sum(u&(d==1)),Ibc=sum(u&(d==2)),abstain=sum(u&(d<0))))
        if name.startswith("F0_then_"):continue
        for test,(pp,dd) in retained.items():
            for group in ["matched","usable","extra"]:
                k=tests[group]&(d>=0)&(dd>=0)
                if not k.any():continue
                b=B.assess(t[k],p[k],d[k]);m=B.assess(t[k],pp[k],dd[k])
                common.append(dict(reference=name,comparison=test,group=group,n=sum(k),Ibc=sum(t[k]==2),
                            **{"change_"+v:m[v]-b[v] for v in ["AP","low","recall","precision_083","loss","balanced","TP","FP"]}))
    frame=pd.DataFrame(rows)
    for name,data in [("later",frame),("later_gates",gates),("common_support",common),("subtypes",subs)]:
        pd.DataFrame(data).to_csv(R/(name+".csv"),index=False)
    j="V105_"+decision["diagnostic"]
    print(frame[frame.key.isin(["F0","F0_then_V102_lgb__full",j,"F0_then_"+j])&frame.group.eq("enrolled")][
        ["key","TP","FP","supported","Ibc","recall","precision_083","AP","gates"]].round(4).to_string(index=False))
if __name__=="__main__":main()
