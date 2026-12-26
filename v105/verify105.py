"""Independent checks on parent alignment, folds, completeness and reporting."""
from select105 import *
from score103 import stats
def main():
    locked(R/"plan.json");locked(R/"seal.json")
    h,x,y,tr,te,f,s=layout()
    o=h.original.values;q=h.Q_D.values
    assert np.all(y[te]==-1)
    assert np.array_equal(masks(h,tr)[0],o[tr])
    assert set(pd.read_csv(R/"masks.csv")["mask"])==set(MASKS)
    assert [code(i) for i in range(len(POL))]==pd.read_csv(R/"policies.csv").key.tolist()
    seen=set()
    audits=0
    for mode,count in [("outer",5),("boot",25),("screen",131)]:
        for k in range(count):
            label=f"{mode}_{k:03}.npz"
            with np.load(CACHE/label,allow_pickle=False) as a,np.load(F/label,allow_pickle=False) as b:
                assert b["bank_hash"].item()==B.sha(CACHE/label)
                assert a["stamp"].item()==B.sha(R/"plan.json")
                sizes=a["sizes"];nc,nt,ns,n=sizes
                v=a["idx"];u=a["training"];logs=a["log"]
                roles_=[u]+list(np.split(v,np.cumsum(sizes)[:-1]))
                assert all(not np.intersect1d(left,right).size for left,right in combinations(roles_,2))
                assert not np.intersect1d(np.r_[u,v],te).size
                assert np.isin(np.r_[u,v],tr).all()
                assert np.array_equal(b["ids"],roles_[-1])
                assert (s[roles_[1]]==0).all() and (s[roles_[2]]==1).all()
                outer=4 if mode=="screen" else k%5
                fitfolds={(outer+1)%5,(outer+2)%5}
                if mode=="screen":fitfolds.add(2)
                assert set(f[u])==fitfolds and set(f[roles_[-1]])=={outer}
                assert set(f[roles_[1]])==set(f[roles_[2]])=={3 if mode=="screen" else (outer+3)%5}
                if mode!="screen":
                    assert set(f[roles_[3]])=={(outer+4)%5}
                    i,nq,_=choice(b["inner"][:,None,:])
                    assert i==int(b["chosen"]) and nq==int(b["qualified"])
                if mode=="outer":
                    assert not set(roles_[-1])&seen
                    seen.update(roles_[-1])
                if mode=="screen" and k!=130:assert np.all(h.redshift.values[v]>0)
                for fi,pi,branch,amount,ia,ii,ibc,borrow in logs:
                    ix=u[o[u]] if pi==0 else u
                    if branch>=0:ix=ix[q[ix]==branch]
                    assert len(ix)==amount and np.array_equal(np.bincount(y[ix],minlength=3),[ia,ii,ibc])
                    assert bool(borrow)==(branch>=0 and min(ia,ii,ibc)<25)
                assert b["metrics"].shape==(1728,8,19)
                # Recompute a changing subset by the earlier implementation.
                test=roles_[-1]
                bank=a["scores"][:,:,:,-n:]
                par=b["pars"];metrics=b["metrics"]
                for j in [reference(0),reference(1),(k*67+18)%1728]:
                    p,d=apply(bank,j,par[j],q[test])
                    take=o[test]
                    expected=stats(y[test][take],p[take],d[take])[0]
                    for field in METRICS[:17]:
                        assert np.isclose(expected[field],metrics[j,0,I[field]],rtol=0,atol=1.e-10,equal_nan=True)
                    audits+=1
                if mode=="outer":
                    for j in range(0,len(POL),3):
                        assert np.allclose(metrics[j:j+3,0,0],metrics[j,0,0])
                        assert metrics[j,0,I["coverage"]]==1.
    assert seen==set(tr)
    full=pd.read_csv(DEV/"full_grid.csv",float_precision="round_trip").query("group=='original'")
    info=json.loads((DEV/"selection.json").read_text())
    win,n,_=choice(full[METRICS].values[:,None,:])
    assert code(win)==info["diagnostic"] and n==info["numeric_eligible"] and not info["qualified"]
    replay=pd.read_csv(DEV/"replay.csv")
    assert (replay.passed==replay.n).all()
    print("Verified 161 banks, five disjoint outer folds,",len(seen),"outer parents and",audits,"independent score checks",flush=True)
if __name__=="__main__":main()
