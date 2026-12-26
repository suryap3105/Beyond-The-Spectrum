from common import *
import numpy as np, pandas as pd
D=ROOT/"data/processed"
if (D/"FINAL_TEST_IDS.txt").exists():
    raise RuntimeError("Run the assembly checks before locking")
with run(3,"3.6-validation"):
    q=pd.read_parquet(D/"oanet08_dataset.parquet")
    raw=pd.read_parquet(D/"screen.parquet")
    m=raw[raw.reason.eq("pass")].set_index("oid",verify_integrity=True)
    assert set(m.index)==set(q.oid) and m.parent.is_unique
    assert not q.duplicated(["oid","pid","band"]).any()
    assert q.family.isin(["Ibc","Ia","II"]).all() and q.band.isin([0,1]).all()
    assert q.rb.ge(.55).all() and (q.flux>=3*q.sigma).all()
    assert q.groupby("oid").source.nunique().max()==1
    assert q.groupby("oid").family.nunique().max()==1
    assert q.groupby("oid").parent.nunique().max()==1
    assert q.groupby("oid").size().min()>=6
    assert q.groupby("oid").mjd.agg(lambda v:np.floor(v).nunique()).min()>=2
    assert pd.crosstab(q.oid,q.band).min().min()>=2
    assert np.max(q.mjd-q.trigger)<=90
    offset=q.mjd-q.oid.map(m.mjd)
    assert offset.groupby(q.oid).min().lt(-.005).all()
    assert offset.groupby(q.oid).max().gt(.005).all()
    cuts=pd.read_csv(OUT/"cutflow.csv")
    for label,c in cuts.groupby("family"):
        assert c.entered.iloc[0]==raw.family.eq(label).sum()
        assert c.entered.iloc[0]-c.removed.sum()==m.family.eq(label).sum()
        np.testing.assert_array_equal(c.remaining.iloc[:-1],c.entered.iloc[1:])
    year=m.index.to_series().map(m.year)
    checks=[]
    for yr,idx in year.groupby(year).groups.items():
        t=q[q.oid.isin(idx)].drop_duplicates("oid")
        narrow=t[t.family.eq("Ibc")]
        checks.append(dict(peak_year=yr,parents=len(t),positive=len(narrow),
          earlier_manifest=t.previously_used.sum(),unmatched=len(t[~t.previously_used]),
          unmatched_Ibc=(~narrow.previously_used).sum(),tns_agree_Ibc=narrow.tns_match.sum(),
          linked_Ibc=narrow.spectrum_link.sum(),unmatched_tns_Ibc=(~narrow.previously_used & narrow.tns_match & ~narrow.identity_registry).sum(),
          unmatched_tns_control=(~t.previously_used & t.tns_match & ~t.identity_registry & t.family.ne("Ibc")).sum()))
    summary=pd.DataFrame(checks)
    save(summary,"window_screen.csv")
    print(summary.to_string(index=False))
    assert len(m)==summary.parents.sum()
    print("All pre-lock checks passed")
