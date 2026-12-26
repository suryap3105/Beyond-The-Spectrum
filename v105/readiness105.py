"""Offline evidence ledger and independent cross-checks. This cannot open V11."""
from frontier105 import frontier
from base105 import *
from prospective import evaluate
from itertools import product
import math

def check_frontier():
    # Compare with exhaustive Cartesian products of all tie-preserving threshold choices.
    rng=np.random.default_rng(105811)
    for j in range(64):
        s=rng.integers(-1,5,12)
        t=rng.random(12)<.4
        blocks=np.arange(12)%3
        curves=[]
        for b in range(3):
            pts=[]
            for c in range(6):
                u=(blocks==b)&(s>=c)
                pts.append((sum(u&~t),sum(u&t)))
            curves.append(pts)
        expected=np.zeros(13,int)
        for setting in product(*curves):
            f,p=np.sum(setting,axis=0)
            expected[f:]=np.maximum(expected[f:],p)
        assert np.array_equal(frontier(s,t,blocks,12),expected)

def run(save=False):
    locked(R/"plan.json");locked(R/"seal.json")
    check_frontier()
    read=lambda k:pd.read_csv(R/(k+".csv"),float_precision="round_trip")
    info=json.loads((DEV/"selection.json").read_text())
    grid=read("development/full_grid").query("group=='original'").sort_values("policy_id")
    assert grid.policy_id.tolist()==list(range(len(POL)))
    gates=pd.DataFrame([evaluate(row) for _,row in grid.iterrows()])
    complete=(grid.supported==grid.enrolled)&(grid.supported_Ibc==grid.Ibc)
    assert np.array_equal(gates.all(axis=1).values&complete.values,grid.eligible_numeric)
    assert grid.eligible_numeric.sum()==info["numeric_eligible"] and complete.sum()==576
    outer=read("development/nested_metrics").query("group=='original' and arm=='test'").iloc[0]
    assert evaluate(outer)==info["outer_numeric"]
    later=read("later")
    gs=read("later_gates")
    for z in later.itertuples():
        assert z.gates==sum(evaluate(z._asdict()).values())
        assert z.miss_to_Ia+z.miss_to_II+z.miss_abstain+z.TP==z.Ibc
        assert z.supported_Ibc+z.miss_abstain==z.Ibc
        assert z.FP_Ia+z.FP_II==z.FP
    rank=read("frontier")
    assert len(rank)==576 and (rank.TP_both<=rank.TP_04).all()
    variance=read("variance_shares")
    for k,g in variance.groupby(["mode","rep"]):
        assert len(g)==127 and g.term.nunique()==127
        for field in g.columns[4:]:
            assert g[field].isna().all() or (g[field].notna().all() and np.isclose(g[field].sum(),1.,atol=1e-9))
    comparisons={}
    for key in ["F0","F0_then_V102_lgb__full","V105_"+info["diagnostic"],"F0_then_V105_"+info["diagnostic"]]:
        subset=later[(later.key==key)&(later.group=="enrolled")]
        assert len(subset)==1
        z=subset.iloc[0]
        result=evaluate(z)
        assert gs[(gs.key==key)&(gs.group=="enrolled")].set_index("metric").passed.to_dict()==result
        comparisons[key]=dict(scored=int(z.supported),Ibc=int(z.Ibc),TP=int(z.TP),FP=int(z.FP),
                recall_gap_in_cases=max(0,math.ceil(z.Ibc*GATES["recall"][0])-int(z.TP)),passes=result)
    assert info["independent_Ibc"]==0 and not info["advance"] and not info["qualified"]
    state=dict(version=D["stage"],date=D["date"],decision="No architecture advances",open_V11=False,
          historical=dict(numeric_and_coverage_pass=int(grid.eligible_numeric.sum()),total=len(grid),
             full_support=int(complete.sum()),outer_pass=info["outer_numeric"],paired=info["paired"]),
          limits={k:dict(target=float(v),direction="minimum" if s==1 else "maximum") for k,(v,s) in GATES.items()},
          archival_only=comparisons,independent_Ibc=info["independent_Ibc"],required_independent_Ibc=MINIMUM,
          earliest_original_protocol=OPEN.isoformat(),prospective_registration_verified_here=False,
          metadata_receipt_verified_here=False,independent_paired_loss_upper_vs_V97=None,maximum_paired_loss_increase=.025,
          next_action="V10.1 representative development cohort and V10.2 timed inputs. Keep independent outcomes closed.")
    dest=R/"readiness.json"
    if save:dest.write_text(json.dumps(state,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    assert json.loads(dest.read_text())==state
    print("Checked 64 exhaustive cutoff examples, all historical decisions,",len(later),"archive rows and 31 variance decompositions. V11 closed.")
if __name__=="__main__":run("--save" in sys.argv)
