from core6 import *
def replay(out):
    folder=R/"v10_n8/results"
    points=rows(folder/"operating_points.csv")
    previous=rows(folder/"paired_transitions.csv.gz")
    scores={r["oid"]:r for r in rows(folder/"channel_scores.csv.gz")}
    result=[]
    for r in points:
        if r["panel"] not in ("development","chronological") or r["aggregation"]!="primary" or r["budget"]!="binding" or r["model"]!="B":continue
        cohort=[a for a in previous if all(a[k]==r[k] for k in ("panel","aggregation","budget","model"))]
        assert len(cohort)==int(r["n"])==len({x["oid"] for x in cohort})
        for arm,k in (("H","H_call"),("B","model_call")):
            b=next(p for p in points if p["panel"]==r["panel"] and p["aggregation"]=="primary" and p["budget"]=="binding" and p["model"]==("A" if arm=="H" else "B"))
            tp=fp=matched=disagree=0
            for x in cohort:
                call=x[k]=="True"
                if x["oid"] in scores:
                    matched+=1
                    disagree+=int((float(scores[x["oid"]][arm])>float(b["cut"]))!=call)
                tp+=int(call and x["truth"]=="Ibc");fp+=int(call and x["truth"]!="Ibc")
            require((tp,fp)==(int(b["TP"]),int(b["FP"])),"binding calls")
            result.append(dict(panel=r["panel"],arm=arm,parents=len(cohort),TP=tp,FP=fp,cut=b["cut"],
                            saved_scores_matched=matched,score_disagreements=disagree))
    require(len(result)==4,"missing arms")
    save(out/"reports/benchmark.csv",result)
