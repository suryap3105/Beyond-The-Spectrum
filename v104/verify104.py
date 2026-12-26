"""Check branch algebra, training identities, score alignment and primary cuts without later outcomes."""
from policy104 import *
def seal():
    required=["base104.py","train104.py","design.json","policy104.py","predict104.py","variation104.py","verify104.py"]
    sources=[HERE/n for n in required]+[PRE/"reproduction.json"]
    files=[*M.glob("*.joblib"),*RAW.glob("*")]
    files+=[R/k for k in ["fits.csv","predictions.npz","calibration.csv","controls.csv","models.json",
                    "training_variation.npz","flux.npz","challenges.npz","replay.csv"]]
    files+=[R/("roles_"+fam+ext) for fam in FAMILIES for ext in [".npz",".csv"]]
    if not all(f.is_file() for f in sources+files):raise ValueError("Incomplete inputs")
    if (R/"seal.json").exists():raise FileExistsError("Forecast seal exists")
    (R/"seal.json").write_text(json.dumps(dict(sha256={p.relative_to(HERE.parent).as_posix():B.sha(p) for p in sources+files}),indent=1))
def test():
    raw=np.array([[.2,.3,.5,.6,.8,.25],[.55,.3,.15,.4,.95,.6]])
    assert np.allclose(forecast(raw,"soft","raw",[])[0],[.4,.12,.48])
    assert np.allclose(forecast(raw,"direct","raw",[])[0],[.3,.45,.25])
    assert np.array_equal(decision(forecast(raw,"hard","raw",[]),"hard",.7),[2,0])
    assert np.allclose(forecast(raw,"flat","stage",[1.,1.]),raw[:,:3])
    assert np.allclose(forecast(raw,"direct","stage",[1.,1.])[:,2],raw[:,5])
    assert np.allclose(forecast(raw,"soft","temp",[1.]),forecast(raw,"soft","stage",[1.,1.]))
    p=forecast(raw,"soft","raw",[])
    assert decision(p,"soft",1.0000000000000002).max()<2
    h,x,y,tr,te,f=roster()
    fits=pd.read_csv(R/"fits.csv")
    for item in tasks():
        fam,pop,view=item
        tab=fits[fits.name.eq(tag(item))]
        assert len(tab)==48
        for row in tab.itertuples():
            excluded=EX[row.exclusion]
            use=~np.isin(f[tr],excluded)
            if pop=="original":use&=h.original.values[tr]
            if row.stage=="within":use&=y[tr]!=0
            ix=tr[use]
            assert len(ix)==row.n and sum(y[ix]==2)==row.Ibc
            assert hashlib.sha256("|".join(h.index[ix]).encode()).hexdigest()==row.train_hash
    valid=h.ok_gr.values[te]
    for name in ["training_variation","flux","challenges","roles_lgb","roles_extra"]:
        with np.load(R/(name+".npz"),allow_pickle=False) as a:
            assert np.array_equal(a["ids"],h.index[te[valid]])
            if name=="training_variation":
                for fam in FAMILIES:
                    for method,n in [("seeds",12),("parents",48)]:
                        arr=a[fam+"_"+method]
                        assert arr.shape==(n,sum(valid),6) and np.isfinite(arr).all()
            if name=="flux":assert len(a.files)==49
            if name.startswith("roles"):
                for arm in ("flat","soft","direct"):
                    for typ in ("calibration","cutoff","joint"):
                        assert a[arm+"_"+typ+"_d"].shape==(200,sum(valid))
    with np.load(R/"predictions.npz",allow_pickle=False) as a:
        p,d,names=a["p"],a["d"],list(a["keys"])
        assert len(names)==len(tasks())*len(ARMS) and np.array_equal(a["ids"],h.index[np.r_[tr,te]])
        assert np.array_equal(d>=0,np.broadcast_to(h.ok_gr.values[np.r_[tr,te]],d.shape))
        assert np.allclose(p[d>=0].sum(1),1.) and np.isnan(p[d<0]).all()
    for fam in FAMILIES:
        a=inputs((fam,"preserve","blind"),h,tr,te)
        for k in range(-1,5):
            c,t=roles(f[tr],k)
            inner=a["oof"] if k==-1 else a["inner"][k]
            sel=np.flatnonzero(f[tr]==k) if k>=0 else len(tr)+np.flatnonzero(valid)
            raw=a["oof"][sel] if k>=0 else a["later"][valid]
            for arch,cal in ARMS:
                i=names.index(policy(fam,arch,cal))
                par=calibrate(inner[c],y[tr[c]],arch,cal)
                lim=threshold(y[tr[t]],forecast(inner[t],arch,cal,par),arch)
                pp=forecast(raw,arch,cal,par)
                assert np.allclose(pp,p[i,sel],atol=1.e-10,rtol=0)
                assert np.array_equal(decision(pp,arch,lim),d[i,sel])
    assert (y[te]<0).all()
    print("Checked",len(fits),"training roles,",len(names),"policies and",len(FAMILIES)*6*len(ARMS),"primary fold reconstructions",flush=True)
if __name__=="__main__":
    if "--seal" in sys.argv:
        test()
        seal()
        print("Locked",sealed(),"forecast dependencies")
    else:
        print("Verified",sealed(),"forecast dependencies")
        test()
