"""Conservative pre-lock audit for previous releases. No prediction values are read."""
from fetch import *
from scipy.spatial import cKDTree

def xyz(a,d):
    a,d=np.radians(a),np.radians(d)
    return np.column_stack([np.cos(d)*np.cos(a),np.cos(d)*np.sin(a),np.sin(d)])

def exposure(q):
    q=q.copy()
    q["model_screen"]=q.previously_used.copy()
    q["registry_screen"]=q.identity_registry.copy()
    q["near_record"]=False
    q["v07_registry"]=False
    q["v07_phase"]=False
    sources=[]
    for path,category in [
        ("observation_aware_v07_3/results/recruitment/registry.csv","v07_registry"),
        ("observation_aware_v07_3/results/benchmark/screen.csv","v07_phase"),
        ("observation_aware_v07_4/results/screen.csv","v07_phase"),
        ("v101_102i/ztf_points.csv","observations"),
        ("v10_n5/results/envelope_roster.csv","registry"),
        *[(s,"model") for s in ["v101_102j/training.csv","v101_102j/common_scores.csv","v101_102j/exact_ibc.csv",
          "v101_102l/predictions.csv","v101_102r/results/roster.csv","v101/results/nuclear_roster.csv",
          "v10_npp/results/forced_scores.csv","v10_nplus/results/context_predictions.csv","v10_n/results/pair_scores.csv",
          "v10_n/results/sparse_scores.csv","v10_n5/results/residual_predictions.csv",
          "v10_n5/results/response_scores.csv","v104g_graph/blocked_scores.csv"]],
        *[(s.relative_to(P).as_posix(),"registry") for s in sorted(P.glob("v10*/*exclusions.csv.gz"))]]:
        names=["parent","oid","name","record","canonical_parent","aliases","object_id","id","hint","alias_list","target"]
        t=pd.read_csv(P/path,usecols=lambda k:k in names+["ra","dec"],dtype=str,keep_default_na=False)
        if not len(t):raise ValueError(path)
        tokens=set()
        for k in set(t.columns)&set(names):
            for val in t[k].unique():
                for s in re.split('[|,]',val.lower()):
                    tokens.add(re.sub(r"^(?:sn|at)(?=20)","",re.sub("[^a-z0-9]","",s)))
        hit=q.parent.isin(tokens)|q.oid.str.lower().isin(tokens)
        proximity=pd.Series(False,index=q.index)
        if {"ra","dec"}<=set(t.columns):
            xy=t[["ra","dec"]].apply(pd.to_numeric,errors="coerce").dropna()
            if len(xy):
                dist,_=cKDTree(xyz(xy.ra,xy.dec)).query(xyz(q.ra_deg,q.dec_deg))
                proximity=dist<2*np.sin(np.radians(3/3600)/2)
                q["near_record"]|=proximity&~hit
        if category.startswith("v07"):q[category]|=hit
        if category in ("model","observations","v07_phase"):q["model_screen"]|=hit
        else:q["registry_screen"]|=hit
        sources.append(dict(source=path,screen=category,records=len(t),ids=hit.sum(),Ibc=(hit&q.family.eq("Ibc")).sum(),
                 extra_over_initial=(hit&~q.previously_used).sum(),coordinate_only=(proximity&~hit).sum()))
    save(pd.DataFrame(sources),"exposure_sources.csv")
    q["unmatched"]=~q.model_screen&~q.near_record
    q["strict"]=q.unmatched&~q.registry_screen
    q["strict_exact"]=q.strict&q.tns_match
    q["unmatched_exact"]=q.unmatched&q.tns_match
    cols=["previously_used","v07_phase","v07_registry","model_screen","near_record","registry_screen",
          "unmatched","unmatched_exact","strict","strict_exact"]
    save(q.groupby(["peak_year","family"])[cols].sum().reset_index(),"exposure_year.csv")
    save(q[q.family.eq("Ibc")][["oid","parent","type","peak_year",*cols]],"Ibc_screened.csv")
    return q

if __name__=="__main__":
    if (PROC/"FINAL_TEST_IDS.txt").exists():raise RuntimeError("Pre-lock only")
    with run(3,"extended-prior"):
        q=pd.read_parquet(PROC/"oanet08_dataset.parquet")
        b=exposure(q.drop_duplicates("oid"))
        names=["v07_phase","v07_registry","model_screen","unmatched","unmatched_exact","strict","strict_exact"]
        print(b[b.family.eq("Ibc")].groupby("peak_year")[names].sum().to_string())
        print(b[b.family.eq("Ibc")][names].sum())
        tab=[]
        for start,end in [(2025,2025),(2024,2025),(2023,2025),(2026,2026),(2025,2026)]:
            z=b[b.peak_year.between(start,end)]
            for name in ["unmatched","unmatched_exact","strict","strict_exact"]:
                t=z[z[name]]
                tab.append(dict(start=start,end=end,screen=name,eligible=len(t),Ibc=t.family.eq("Ibc").sum(),
                           Ia=t.family.eq("Ia").sum(),II=t.family.eq("II").sum(),
                           only_registry=t.registry_screen.sum()))
        save(pd.DataFrame(tab),"prospective_windows.csv")
        count=b[b.family.eq("Ibc")][names].sum()
        census=pd.DataFrame(tab)
        primary=census.query("start==2024 and end==2025 and screen=='unmatched_exact'").iloc[0]
        strict=census.query("start==2024 and end==2025 and screen=='strict_exact'").iloc[0]
        page=Path("data/DATA_CARD.md")
        note="""## Extended prior-use audit"""
        write(page,page.read_text(encoding="utf8").split(note)[0].rstrip()+"\n\n"+note+f"""

The initial manifest count above is provisional. Additional [score, roster and registry files](../results/exposure_sources.csv) reduce the number of Ibc without role or proximity matches to {count.unmatched}. In the 0.7.4 screen, {count.v07_phase} match the present Ibc cohort. The 0.7.3 recruitment records mention {count.v07_registry}. These categories can overlap. The broader screen includes previous research rosters even if an individual prediction cannot be verified. Registry-only exposure means an identity match without a detected role in the checked files. Non-matches do not prove historical non-use.

For the proposed 2024–25 peak-year window, exact catalog agreement and the extended role screen leave {primary.Ibc} Ibc among {primary.eligible} parents. A blanket registry veto would remove {primary.Ibc-strict.Ibc} Ibc and {(primary.eligible-primary.Ibc)-(strict.eligible-strict.Ibc)} controls. Its precision estimate would answer a different question. See [planning counts](../results/prospective_windows.csv) and [object-level evidence](../results/Ibc_screened.csv). These are pre-lock counts. The final designation requires author approval.

### Disagreements between type strings

{md(pd.read_csv(OUT/"label_disagreements.csv"))}

String discrepancies do not establish physical disagreements. Exact agreement restricts the available subtype mix. The dates in the report are peak times. Public [TNS staging](https://www.wis-tns.org/node/20752) reports changes to object records, which can also follow other updates.
""")
        print(pd.DataFrame(tab).to_string(index=False))
        q.merge(b[["oid",*names,"near_record","registry_screen"]],on="oid",validate="many_to_one").to_parquet(PROC/"screened.parquet",index=False)
