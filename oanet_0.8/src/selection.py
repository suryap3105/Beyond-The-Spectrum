from phase2 import *
def check():
    registered("preregistration/2026-12-20_drift_addendum.md")
    m,x=inputs()
    frame=pd.read_csv(OUT/"ks.csv").set_index("feature")
    for col in frame.index:
        a,b=[x.loc[m.period==k,col].dropna() for k in [0,1]]
        if len(a) and len(b):
            d,p=ks_2samp(a,b,method="exact")
            np.testing.assert_allclose(d,frame.at[col,"D"],atol=1e-10)
            frame.at[col,"p"]=p
    mask=frame.p.notna()
    frame.loc[mask,"p_BH"]=multipletests(frame.loc[mask,"p"],method="fdr_bh")[1]
    save(frame,"ks_exact.csv",True)
    print("Exact BH",frame.p_BH.lt(.05).sum())
    pred=pd.read_csv(ARCH/"predictions/scores.csv",index_col="oid",float_precision="round_trip")
    cuts=json.loads((ARCH/"configuration/thresholds.json").read_text())
    extra=pd.read_csv(OUT/"prior_supplement.csv",index_col="oid")
    rows=[]
    for code,arm in zip("AB","HB"):
        table=[]
        for label,group in [("early other",m[(m.period==0)&~m.branch.isin(["Ib","Ic"])]),
                            ("later other",m[m.period==1]),("early ordinary",m[(m.period==0)&m.branch.isin(["Ib","Ic"])]),
                            ("supplement",extra.assign(truth="Ibc"))]:
            group=group[group.truth=="Ibc"]
            detected=pred.loc[group.index,code].gt(cuts[code]["binding"])
            count=int(detected.sum())
            table.append([count,len(group)-count])
            rows.append(dict(arm=arm,subset=label,recall=prop(count,len(group)),fisher_other=fisher_exact(table).pvalue if len(table)==2 else ""))
    df=pd.DataFrame(rows)
    save(df,"shared_support.csv")
    print(df.to_string(index=False))
if __name__=="__main__":
    with run(2,"2.5-addendum"):
        check()
