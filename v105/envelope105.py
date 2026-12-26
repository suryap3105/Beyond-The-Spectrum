"""Examine the historical performance envelope without choosing from the later roster."""
from base105 import *
from prospective import evaluate
def main():
    pol=pd.read_csv(R/"policies.csv")
    dev=pd.read_csv(DEV/"full_grid.csv",float_precision="round_trip")
    full=dev[dev.group=="original"].merge(pol,left_on="policy_id",right_on="id",validate="1:1")
    no_rejection=full[(full.retain=="all")&(full.coverage==1.)]
    assert len(no_rejection)==576
    out=[]
    for name,v in [("all",full),("no_rejection",no_rejection)]:
        for m,(limit,direction) in GATES.items():
            vals=v[m].values
            best=np.nanmax(vals) if direction>0 else np.nanmin(vals)
            out.append(dict(group=name,metric=m,relation=">=" if direction>0 else "<=",target=limit,
                       policies=len(v),passes=int(sum(direction*(vals-limit)>=0)),undefined=int(sum(~np.isfinite(vals))),
                       best=best,shortfall=max(0.,direction*(limit-best))))
    table=pd.DataFrame(out);table.to_csv(R/"gate_envelope.csv",index=False)
    print(table[table.group=="no_rejection"].round(4).to_string(index=False))
    rows=[]
    for fam in ["lgb","extra","both"]:
        for arch in ["flat","soft","hard","direct","all"]:
            g=no_rejection.copy()
            if fam!="both":g=g[g.family==fam]
            if arch!="all":g=g[g.arch==arch]
            ok=g[(g.FPR<=.04)&(g.precision_083>=.70)]
            rows.append(dict(family=fam,arch=arch,n=len(g),eligible_precision_FPR=len(ok),max_recall=ok.recall.max(),
                            max_calls=ok.TP.max(),nominal_Ibc=g.Ibc.iloc[0],max_AP=g.AP.max(),max_low=g.low.max(),
                            max_recall_unconstrained=g.recall.max(),best_balanced=g.balanced.min(),max_macro_F1=g.macro_F1.max()))
    pd.DataFrame(rows).to_csv(R/"budget_envelope.csv",index=False)
    grouped=[]
    for field in ["family","population","route","arch","cal","source","cut","retain"]:
        for lev,a in full.groupby(field):
            entry=dict(factor=field,level=lev,n=len(a),no_calls=int(sum(a.TP+a.FP==0)),numeric_and_coverage=int(sum(a.eligible_numeric)))
            for metric in ["TP","FP","AP","low","recall","FPR","macro_F1","loss","balanced","ECE","brier","coverage","abstained_Ibc"]:
                entry[metric]=a[metric].mean()
            grouped.append(entry)
    pd.DataFrame(grouped).to_csv(R/"blind_margins.csv",index=False)
    screen=pd.read_csv(DEV/"selection.csv")
    s=screen[screen.role=="boot"].merge(pol,left_on="policy_id",right_on="id",validate="m:1")
    summary=[]
    for f in COLUMNS:
        for name,q in s.groupby(f):
            summary.append(dict(factor=f,level=name,chosen=len(q),frequency=len(q)/len(s),
                     fully_eligible=sum(q.n_eligible>0),outer_met_gates=sum(q.outer_qualified)))
    pd.DataFrame(summary).to_csv(R/"stability.csv",index=False)
    info=json.loads((DEV/"selection.json").read_text())
    assert info["numeric_eligible"]==int(full.eligible_numeric.sum())
    assert not info["qualified"]
    print("Full-coverage performance bounds")
    print(pd.DataFrame(rows).query("family=='both'").round(4).to_string(index=False))
if __name__=="__main__":main()
