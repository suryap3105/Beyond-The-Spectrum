"""Representation unit tests, frozen prediction checks and descriptive routing diagnostics."""
from common102 import *
from physical import joint, nights, sample, SCHEMA, physical
from predict102 import load,predict
from prospective import GATES,evaluate
from score import groups

def synthetic():
    # Same profile, distinct observed colours. Quadratic rise from -12d to maximum.
    t=np.array([-12.,-10.,-8.,-6.,-4.,-2.,0.,5.,10.,15.,20.,25.,30.,35.,40.,45.,50.,55.,60.,65.,70.,75.])
    p=np.where(t<=0.,100.*((t+12.)/12.)**2,100.-np.minimum(80.,5.*t))
    a=np.asarray([[60000+u*1.05,b,f*(1+b),.05] for u,f in zip(t,p) for b in [0,1]],float)
    q=joint(a,.05,36.,0.,45.,99,32)
    assert np.allclose(q,joint(a,.05,36.,0.,45.,99,32),equal_nan=True)
    assert np.allclose(q[0,[0,1]],27.5-2.5*np.log10([100.,200.])-36.)
    assert np.allclose(q[0,9:12],2.5*np.log10(2.)) and np.allclose(q[0,12:16],0.)
    assert np.isclose(q[0,17],2.5*np.log10(4.)) and np.isclose(q[0,22],.2)
    assert np.allclose(q[0,24:26],12.) and np.isclose(q[0,28],0.) and np.isclose(q[0,8],1.)
    assert np.allclose(q[0,6:8],10.+4.-(50.-p[4])*2./(p[5]-p[4]))
    r=joint(a,.05,36.,.2,45.,99,32)
    assert np.allclose(q[:,3],r[:,3],equal_nan=True)
    assert np.isclose(q[0,1]-r[0,1],.2*2.29)
    s=joint(a[a[:,1]==0],.05,36.,0.,45.,99,32)
    assert np.isnan(s[:,[1,2,3,9,10,11,15,17,25]]).all()
    assert np.isnan(sample(np.array([0.,11.]),np.ones(2),np.ones(2)*.01,4.))
    b=a.copy()
    b[:,2]=-1
    assert np.isnan(joint(b,.05,36.,0.,45.,99,32)).all()
    c=a.copy()
    c[:,0]+=55.
    assert np.allclose(q,joint(c,.05,36.,0.,45.,99,32),equal_nan=True)
    z=np.array([np.nan])
    blank=physical([a],z,np.array([0.]),pd.DataFrame(np.nan,index=[0],columns=HOST),np.full((1,61),np.nan))
    assert all(np.isnan(s).all() for s in blank.values())
    print("Synthetic checks passed")
def main():
    verify(R/"seal.json")
    synthetic()
    h,x,y,te=data()
    tr,ref,f,w=split(h,y,te)
    assert not set(h.parent.iloc[tr])&set(h.parent.iloc[te])
    assert json.loads((R/"features.json").read_text())==SCHEMA
    assert not np.isfinite(x["luminosity"][~h.redshift.gt(0)]).any()
    grid=arms(x)
    info=pd.read_csv(R/"arms.csv",index_col=0,float_precision="round_trip")
    assert len(info)==len(grid)*len(D["families"])
    h,y=B.join_labels(h,y,te)
    gs=groups(h,y,te)
    control=B.get_controls(h,te)["F0"]
    p0,d0=control
    assert np.array_equal(gs["matched"],(d0>=0)&gs["usable"])
    pred={"F0":control}
    rec=[]
    with np.load(R/"predictions.npz",allow_pickle=False) as a:
        for key,r in info.iterrows():
            assert grid[key.split("__")[1]]==r.cols and matrix(x,r.cols).shape[1]==r["columns"]
            pp=a[key+"__prob"]
            dd=a[key+"__decision"]
            valid=h.ok_gr.values[te]
            assert np.array_equal(dd>=0,valid)
            assert np.allclose(pp[valid],B.calibrated(a[key+"__raw"][valid],r.temp))
            assert np.array_equal(dd,B.decisions(pp,r.cut)) and np.isnan(pp[~valid]).all()
            if key.split("__")[1] not in ("base","full"):continue
            new,d=predict(load(key),{k:v[te] for k,v in x.items()},valid)
            assert np.array_equal(d,dd) and np.allclose(new,pp,equal_nan=True,atol=1.e-12,rtol=0)
            rec.append(dict(key=key,rows=len(te),max_error=np.nanmax(abs(new-pp))))
            pred[key]=pp,dd
            keep=d0>=0
            pred["F0_then_"+key]=np.where(keep[:,None],p0,pp),np.where(keep,d0,dd)
    pd.DataFrame(rec).to_csv(R/"checkpoint_checks.csv",index=False)
    routing=[];gates=[];calib=[];reliability=[]
    for key,(p,d) in pred.items():
        for group,j in gs.items():
            if group not in ("enrolled","matched","extra","usable","extra_2025","extra_2026"):continue
            k=j&(d>=0)
            if not k.any():continue
            truth=y[te][k]==2
            pp=p[k,2]
            errors=[]
            for i in range(10):
                take=np.minimum((pp*10).astype(int),9)==i
                if not take.any():continue
                errors.append(abs(pp[take].sum()-truth[take].sum()))
                reliability.append(dict(key=key,group=group,left=i/10,n=sum(take),Ibc=sum(truth[take]),
                                   predicted=pp[take].mean(),observed=truth[take].mean()))
            calib.append(dict(key=key,group=group,n=sum(k),Ibc=sum(truth),observed=truth.mean(),predicted=pp.mean(),
                            ECE=sum(errors)/len(pp),Brier=np.mean((pp-truth)**2)))
            met=B.metrics(y[te][j],p[j],d[j])
            routing.append(dict(key=key,group=group,**met))
            if group in ("enrolled","matched"):
                for field,ok in evaluate(met).items():
                    lim,direction=GATES[field]
                    gates.append(dict(key=key,group=group,metric=field,value=met[field],
                                  limit=lim,relation=">=" if direction>0 else "<=",passed=ok))
    for name,rows in [("gates",gates),("routing",routing),("calibration",calib),("reliability",reliability)]:
        pd.DataFrame(rows).to_csv(R/(name+".csv"),index=False)
    print(pd.DataFrame(routing).query("group=='enrolled'")[["key","enrolled","supported","TP","FP","recall","precision_083"]].to_string(index=False))
    print(pd.DataFrame(calib).query("group=='extra' and not key.str.contains('F0')",engine="python").to_string(index=False))
if __name__=="__main__":main()
