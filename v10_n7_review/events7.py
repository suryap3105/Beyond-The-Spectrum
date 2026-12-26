"""Stage 2. One row per development supernova, including abstentions."""
from common7 import *
import gzip

def dates(dev):
    cat=pd.concat([pd.DataFrame(json.load(gzip.open(p,"rt"))) for p in sorted(S.glob("SN20??.gz"))])
    cat["parent"]=cat["d:fullname"].str.replace("SN ","",regex=False).str.lower()
    ref=pd.read_csv(R/"v101s/results/joint_parents.csv").set_index("object_id").loc[dev.index]
    assert ref.parent.equals(dev.parent)
    c=ref[["ra","dec","parent"]].rename_axis("object_id").reset_index().merge(cat,on="parent")
    dist=np.hypot((c.ra-pd.to_numeric(c["d:ra"],errors="coerce"))*np.cos(np.deg2rad(c.dec)),c.dec-pd.to_numeric(c["d:declination"],errors="coerce"))*3600
    c=c[dist<3].copy()
    c["utc"]=pd.to_datetime(c["d:discoverydate"],format="mixed",errors="coerce")
    d=c.groupby("object_id").utc
    mjd=(d.min().where(d.nunique()==1)-pd.Timestamp("1858-11-17")).dt.total_seconds()/86400
    old=pd.read_csv(R/"v10/inputs/identity_records.csv.gz",low_memory=False)
    old=old[old.discovery_mjd.notna()].groupby("parent").discovery_mjd
    fallback=dev.parent.map(old.min().where(old.nunique()==1))
    dt=mjd.reindex(dev.index).fillna(fallback)
    return dt,np.select([dev.index.isin(mjd.dropna().index),dt.notna()],["catalogue name + sky","identity ledger"],"unavailable")
def run():
    check(O/"freeze.json")
    p,neg,panels=populations()
    dev=panels["development"]
    z=means()
    h=read(V/"H_oof.csv").loc[dev.index]
    x=features().loc[dev.index]
    ledger=read(R/"v10_nplus/results/ledger.csv").loc[dev.index]
    host=read(R/"v10_nplus/results/host_context.csv").loc[dev.index]
    q=dev[["parent","truth","branch","fold","trigger"]].copy()
    q["subtype"]=ledger.subtype
    q["discovery_mjd"],q["date_source"]=dates(dev)
    for col,new in [("discovery_mjd","discovery_date"),("trigger","trigger_date")]:
        q[new]=pd.to_datetime(q[col],unit="D",origin="1858-11-17").dt.strftime("%Y-%m-%d")
    q["survey"]="ZTF"
    q["source"]=ledger.source
    q["redshift_diagnostic"]=ledger.z
    q["redshift_reference"]=ledger.reference_z
    q["host_id"]=host.galaxy
    q["host_confidence"]=host.confidence
    q["host_offset"]=host.offset
    q["H_native"]=h.native
    q["H_probability"]=h.score
    y=q.truth.eq("Ibc").to_numpy()
    for method,prefix in [("A","H"),("B","candidate")]:
        score=z.loc[q.index,method].to_numpy()
        q[prefix+"_score"]=score
        q[prefix+"_rank"]=rankdata(-score,method="min")
        q[prefix+"_negatives_ahead"]=len(score[~y])-np.searchsorted(np.sort(score[~y]),score)
        for budget in CAP:
            q[prefix+"_"+budget]=ranked(score,y,budget)
            q[prefix+"_fixed_"+budget]=score>threshold(z.loc[neg,method].values,budget)
    q["residual"]=q.candidate_score-q.H_score
    q["H_prediction"]=q.H_binding
    # Descriptive flags may overlap. Truth-dependent confusers never enter the fit.
    q["region_A_H_alert"]=q.H_binding
    q["region_B_near_miss"]=~q.H_binding & q.H_secondary
    q["region_C_confuser"]=~y & (q.H_binding|q.candidate_binding)
    q["candidate_prediction"]=q.candidate_binding
    q["transition"]=np.select([y&q.H_binding&q.candidate_binding,y&q.candidate_binding,y&q.H_binding,y,
                  q.H_binding&q.candidate_binding,q.candidate_binding,q.H_binding],
                 ["both_TP","candidate_only_TP","H_only_TP","both_missed","both_FP","candidate_only_FP","H_only_FP"],"both_TN")
    fields="n nights span sn3 snr peak g_n r_n pairs precise color err first_color last_color dc dc_rate dc_z peak_sd inside r_tpeak g_tpeak lag r_rise_t r_fade_t r_rise r_fade r_fade_rate r_dm10 r_dm15 r_dm25 g_dm15 r_sig g_sig".split()
    q=q.join(x[fields])
    q["supported"]=q.sn3.ge(2)&q.nights.ge(2)&q.H_probability.notna()
    q["rise_and_fade_supported"]=q.r_rise_t.ge(2)&q.r_fade_t.ge(2)&q.r_n.ge(3)
    assert q.host_id.dropna().is_unique
    assert np.allclose(q.H_score,logit(q.H_probability.clip(.0001,.9999)).fillna(-12),atol=1e-8)
    counts=q.transition.value_counts().reindex(["both_TP","candidate_only_TP","H_only_TP","both_missed",
                  "both_FP","candidate_only_FP","H_only_FP","both_TN"],fill_value=0)
    assert counts.tolist()==[12,3,0,30,12,6,6,800],counts
    save(q.reset_index(),"event_transition.csv")
    save(counts.rename("events").reset_index(),"transition_counts.csv")
    print(counts,"discovery dates",q.discovery_date.count(),flush=True)
    print(q[q.transition.isin(["candidate_only_TP","both_FP","candidate_only_FP"])][["parent","branch","H_rank","candidate_rank","residual","n","pairs","color","err","r_dm15"]].round(3))
    seal("audit_lock",[W/"events7.py",O/"freeze.json",O/"event_transition.csv",O/"transition_counts.csv"])
if __name__=="__main__":run()
