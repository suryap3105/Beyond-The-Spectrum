from common import *
from metrics import prop
import numpy as np,pandas as pd
with run("reference","published-counts","configs/literature.json"):
    sources=json.loads((OUT/"literature_sources.json").read_text())
    records=json.loads(Path("configs/literature.json").read_text())
    rows=[]
    for s in records:
        assert any(r["id"]==s["id"] for r in sources)
        row=dict(model=s["model"],context=s["setting"],source=f"[Fig. {s['figure']}, p. {s['page']}](https://arxiv.org/pdf/{s['id']}#page={s['page']})")
        if "matrix" in s:
            a=np.array(s["matrix"])
            assert a.sum()==s["N"] and a.shape==(5,5)
            row.update(recall=prop(a[-1,-1],a[-1,:].sum()),precision=prop(a[-1,-1],a[:,-1].sum()),
                       false_calls=a[:-1,-1].sum(),fpr=prop(a[:-1,-1].sum(),a[:-1].sum()))
        else:row.update(transcribed=s["source_value"])
        rows.append(row)
    frame=pd.DataFrame(rows).fillna("")
    save(frame,"published.csv")
    print(frame[["model","recall","precision"]].to_string(index=False))
    write(OUT/"literature.md",f"""# Published Ibc results | Surya

These are contextual comparisons. None was evaluated on OANet's exact parents and decision policy. A multiclass argmax may spend a different false-alert budget. Survey, time coverage, taxonomy, class proportions, access to redshift and simulation all matter.

{md(frame.iloc[:3][["model","recall","precision","fpr","source"]])}

We transcribed integer cells from the cited figures into configs/literature.json and checked totals. Rows are spectroscopic classes, columns predicted classes, Ibc last. Estimates here pool count cells. Brackets give our 95% Wilson intervals treating events as independent, without accounting for shared folds. This differs from the authors' across-fold summaries. A false call here means any non-Ibc assigned the Ibc label. Repeated cross-validation training can induce dependence.

## Published figure entries without reconstructible 95% limits

{md(frame.iloc[3:][["model","context","transcribed","source"]])}

These are source transcriptions, excluded from inferential comparisons. The figures do not give the integer counts or object-level paired predictions needed to compute the requested intervals. ALeRCE reports a central 90% spread over test splits. It cannot be converted into a 95% confidence interval from that figure. We do not impute missing uncertainties.

The photometric model in [Villar et al., equation 1](https://arxiv.org/pdf/1905.07422#page=4) combines a logistic rise and plateau with an exponential tail. Its fitted time offset is distinct from maximum light. Superphot+ uses a separate empirical parametrization and a different class decision. See [de Soto et al.](https://arxiv.org/abs/2403.07975) and [Hosseinzadeh et al.](https://arxiv.org/abs/2008.04912).
""")
