"""Regenerate development folds and metric tests without opening the sealed data."""
from common import *
import pandas as pd
import hashlib
from protocol import rolling,before
from metrics import prop

def development():
    receipt=json.loads((ROOT/"preregistration/FINAL_LOCK.json").read_text())
    path=ROOT/"data/processed/development.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=receipt["development_sha256"]:
        raise ValueError("Development input changed")
    q=pd.read_parquet(path)
    if not q.peak_year.le(receipt["development_end"]).all() or len(q.parent.unique())!=receipt["development_parents"]:
        raise ValueError("Unexpected development coverage")
    return q

def audit():
    data=development()
    # The only historical identity file necessary is the old frozen training manifest.
    train=pd.read_csv(ARCH/"data/training_manifest.csv",usecols=["parent","oid"])
    parents=train.parent.str.lower().str.replace("[^0-9a-z]","",regex=True).str.replace("^(?:sn|at)(?=20)","",regex=True)
    a=data.drop_duplicates("parent").set_index("parent",verify_integrity=True)
    a["hb_clear"]=~(a.index.isin(parents)|a.oid.isin(train.oid)) & a.ebv.notna()
    a["Ibc"]=a.family.eq("Ibc")
    memberships=[]
    table=[]
    for year,fit,val,purge in rolling(data):
        assert not (set(fit)&set(val)) and not (set(purge)&set(fit))
        assert a.loc[fit].peak_year.lt(year).all() and a.loc[val].peak_year.eq(year).all()
        v=a.loc[val]
        h=v[v.hb_clear]
        early=data[data.parent.isin(fit)]
        late=data[data.parent.isin(val)]
        shared=len(set(early.pid)&set(late.pid))
        assert not shared and early.mjd.max()<late.mjd.min()
        table.append(dict(validate=year,train=len(fit),train_Ibc=int(a.loc[fit].Ibc.sum()),embargo=len(purge),
                          validation=len(val),Ibc=int(v.Ibc.sum()),share=prop(int(v.Ibc.sum()),len(val)),
                          HB_clear=len(h),HB_clear_Ibc=int(h.Ibc.sum()),shared_parents=0,shared_pids=shared,
                          last_fit=early.mjd.max(),first_validation=late.mjd.min()))
        for role,ids in (("train",fit),("validate",val),("embargo",purge)):
            memberships.append(a.loc[ids,["oid","peak_year","family","hb_clear"]].reset_index().assign(fold=year,role=role))
    table=pd.DataFrame(table)
    members=pd.concat(memberships,ignore_index=True)
    assert not members.duplicated(["parent","fold"]).any()
    pooled=members[members.role.eq("validate")]
    assert pooled.parent.is_unique and set(pooled.parent)==set(a.index[a.peak_year.gt(a.peak_year.min())])
    save(members,"development_membership.csv")
    save(table,"rolling_audit.csv")
    train_ids=data.groupby("parent").mjd.max().lt(before(2024))
    save(train_ids.rename("eligible").reset_index(),"last_training_pool.csv")
    write(OUT/"protocol_audit.md",f"""# Development split audit | Surya

{md(table.round(4))}

Year is the BTS peak year. The time guard removes any training history ending on or after the start of the validation year minus 60 days. The purged parents can re-enter later training periods. Each validation parent appears once in the pooled predictions. The first year contributes training objects only. Wilson 95% intervals describe cohort proportions. No model scores enter this report.

The development partition contains {len(a)} parents including {a.Ibc.sum()} Ibc. The validation pool contains {len(pooled)} parents including {pooled.family.eq('Ibc').sum()} Ibc. The final training time guard retains {train_ids.sum()} parents and excludes {(~train_ids).sum()}. Shared exposure identifiers are checked at the level of recorded processing IDs. Shared template or calibration data remain unresolved.

HB_clear excludes frozen training, calibration and cutoff manifest identities and missing extinction proxies. These counts are upper bounds before checking native inference support. Earlier validation years can precede some original H/B training observations. They do not constitute forward tests for the frozen models. Report empty or single-class comparisons explicitly. Rows with fewer than five Ibc cannot support stable subtype inferences.
""")
    print(table.to_string(index=False))
if __name__=="__main__":
    if len(sys.argv)==1 or sys.argv[1]=="2":
        with run(4,"4.2","preregistration/PREREG_0.8.md"):
            audit()
    if len(sys.argv)==1 or sys.argv[1]=="3":
        with run(4,"4.3","preregistration/PREREG_0.8.md"):
            subprocess.run([sys.executable,"-B","tests/test_protocol.py"],check=True)
