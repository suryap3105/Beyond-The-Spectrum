"""Chronological nested selection, qualification, and one sealed deployable recipe."""
from dataclasses import asdict,replace
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from v99_protocol import ROOT,CACHE,CL,SEED,csv,save_json,sha,jsonfile
from v99_heads import Data,Recipe,Routed
from v99_temporal_split import schedule,available_inner
from v99_calibration import fit as calibrate,apply
from v99_frontier import choose,decisions,metrics

def data():
    h=pd.read_csv(ROOT/"lineage/parents.csv").set_index("object_id")
    bank=joblib.load(CACHE/"physics.joblib");p,m=joblib.load(CACHE/"posterior.joblib")
    if not np.array_equal(h.index,bank["ids"]):raise ValueError("Feature identity mismatch")
    return Data(h,bank,p,m)

def infer(model,D,idx,cal,threshold):
    raw,eff,route=model.predict(D,idx)
    p=apply(raw,eff,cal);support=route!="abstain";p[~support]=cal["target"]
    return p,decisions(p,support,threshold),route

def setup_cal(raw,y,which,aware):
    p,e,r=raw
    sl=which[r[which]!="abstain"]
    return calibrate(p[sl],y[sl],e[sl],aware)

def prediction_frame(h,idx,p,d,route):
    t=h.iloc[idx][["parent","subtype","truth","Q_D","Q_U","redshift"]].copy()
    t[CL]=p;t["decision"]=np.array([*CL,"abstain"])[d];t["route"]=route
    t["S_m"]=route!="abstain";return t.reset_index()

def calibration_for(model,D,b):
    ix=np.r_[b["cal"],b["threshold"]];y=D.h.iloc[ix].truth.map(CL.index).to_numpy()
    raw=model.predict(D,ix);n=len(b["cal"])
    cal=setup_cal(raw,y,np.arange(n),model.recipe.prior)
    p=apply(raw[0][n:],raw[1][n:],cal)
    threshold=choose(y[n:]==2,p[:,2],raw[2][n:]!="abstain")
    return cal,threshold

class Study:
    def __init__(self,D):
        self.D=D;self.h=D.h;self.blocks=schedule(D.h);self.trace=[];self.rows=[];self.matchlog=[]
        self.rawcache={};self.measures={};self.frames={}
        deps=[Path(__file__).with_name("v99_"+v+".py") for v in ("study","heads","fusion","calibration","frontier","temporal_split","reconcile","phase_clock","censored")]
        deps += [CACHE/"physics.joblib",CACHE/"posterior.joblib",ROOT/"protocol/design.json",ROOT/"lineage/parents.csv"]
        key=hashlib.sha256("".join(sha(p) for p in deps).encode()).hexdigest()[:16]
        self.store=CACHE/"trials"/key;self.store.mkdir(exist_ok=True,parents=True)
    def evaluate(self,rec,j):
        key=(rec,j)
        if key in self.measures:return self.measures[key]
        base=replace(rec,prior=False);b=self.blocks[j]
        f=self.store/(base.key()+"_"+str(j)+".joblib")
        ix=np.r_[b["cal"],b["threshold"],b["test"]]
        if not f.exists():
            model=Routed().fit(self.D,b,base)
            prod=model.predict(self.D,ix)
            tmp=f.with_suffix(".tmp");joblib.dump((prod,model.matches),tmp,compress=1);tmp.replace(f)
        raw,matches=joblib.load(f);y=self.h.iloc[ix].truth.map(CL.index).to_numpy()
        a=len(b["cal"]);c=a+len(b["threshold"]);q=setup_cal(raw,y,np.arange(a),rec.prior)
        p=apply(raw[0],raw[1],q);r=raw[2];p[r=="abstain"]=q["target"]
        threshold=choose(y[a:c]==2,p[a:c,2],r[a:c]!="abstain")
        d=decisions(p[c:],r[c:]!="abstain",threshold)
        m=metrics(y[c:],p[c:],d)
        self.frames[key]=prediction_frame(self.h,b["test"],p[c:],d,r[c:]).assign(fold=j,threshold=threshold,recipe=rec.key())
        self.measures[key]=m
        self.rows.append(dict(fold=j,recipe=rec.key(),unique_training=len(b["train"]),threshold=threshold,**m))
        if matches:self.matchlog.extend(matches)
        return m
    def compare(self,a,b,inner,boundary=None):
        x=pd.DataFrame([self.evaluate(a,i) for i in inner]);y=pd.DataFrame([self.evaluate(b,i) for i in inner])
        def objective(t):return t.AP.mean()-.25*t.AP.std(ddof=0)+.5*t.low.mean()
        delta=x.mean()-y.mean();j=objective(x)-objective(y)
        ok=(j>0 and delta.AP>0 and (x.AP>y.AP+1e-12).sum()*2>=len(x) and delta.log_loss<=.025 and delta.balanced_loss<=.05 and min(delta.Ia_recall,delta.II_recall)>=-.05)
        if boundary:ok=ok and delta[boundary+"_boundary_AP"]>0
        return j,bool(ok),delta
    def select(self,outer):
        inner=available_inner(self.blocks,outer)
        if len(inner)<2:raise ValueError("Insufficient historical selection blocks")
        current=Recipe(base="legacy",gamma=0.)
        stages={}
        def trial(stage,control,options,boundary=None):
            winner=control;best=0.
            for candidate in dict.fromkeys(options):
                j,ok,delta=self.compare(candidate,control,inner,boundary)
                self.trace.append(dict(outer=outer,stage=stage,control=control.key(),candidate=candidate.key(),inner_folds="|".join(map(str,inner)),
                     delta_J=j,admissible=ok,**{"delta_"+k:v for k,v in delta.items()}))
                if ok and j>best:best=j;winner=candidate
            # Also save a prespecified experimental comparison when the repair is rejected.
            options=list(options)
            stages[stage]=(control,max(options,key=lambda s:self.compare(s,control,inner,boundary)[0]),winner)
            print("outer",outer,stage,winner.key(),flush=True)
            return winner
        current=trial("R1",current,[Recipe(base="F0"),Recipe(base="C",gamma=0.)])
        current=trial("R2",current,[Recipe(base=f,gamma=g) for f,g in [("F1",.5),("F2",.5),("F3",.5),("F2",0.)]])
        if np.mean([self.evaluate(current,i)["AP"] for i in inner])<.50:
            current=trial("F4",current,[Recipe(base="F4",gamma=.5)])
        current=trial("R3",current,[replace(current,prior=True)])
        current=trial("R4",current,[replace(current,expanded=True)])
        current=trial("R5",current,[replace(current,phase=True)])
        independent=replace(current,union="I");shared=replace(current,union="U")
        _,cov_qual,_=self.compare(shared,independent,inner)
        # Correlated and independent reference noise are compared under identical union routing.
        stages["R6_covariance"]=(independent,shared,shared if cov_qual else independent)
        current=trial("R6",current,[shared] if cov_qual else [independent])
        global_recipe=current
        ia=trial("R7",global_recipe,[replace(global_recipe,ia=True)],"Ia")
        ii=trial("R8",global_recipe,[replace(global_recipe,ii=True)],"II")
        if ia.ia and ii.ii:current=trial("R9",global_recipe,[replace(global_recipe,ia=True,ii=True)])
        else:current=ia if ia.ia else ii
        stages["R9"]=(global_recipe,current,current)
        return current,stages
    def run(self):
        seal=ROOT/"deployment/forecast_seal.json"
        if seal.exists():
            for path,digest in json.loads(seal.read_text()).items():
                if sha(path)!=digest:raise ValueError("Sealed forecast dependency changed: "+path)
            return
        allpred=[];selected=[]
        for k in [4,5,6,7,8]:
            rec,stages=self.select(k)
            if k==8:break
            for name,(base,candidate,winner) in stages.items():
                for role,r in [("control",base),("trial",candidate),("admitted",winner)]:
                    self.evaluate(r,k);allpred.append(self.frames[r,k].assign(stage=name,role=role))
            self.evaluate(rec,k);selected.append(self.frames[rec,k])
            for red in ["none","dilation","luminosity","explicit","full"]:
                r=Recipe(base="F2",regime=red)
                self.evaluate(r,k);allpred.append(self.frames[r,k].assign(stage="redshift_"+red,role="trial"))
            csv(pd.DataFrame(self.rows),"chronology/learning_curves.csv")
        csv(pd.concat(allpred),"chronology/arm_forecasts.csv.gz")
        csv(pd.concat(selected),"chronology/selected.csv.gz")
        csv(pd.DataFrame(self.trace),"chronology/admission.csv")
        csv(pd.DataFrame(self.rows),"chronology/learning_curves.csv")
        csv(pd.DataFrame(self.matchlog).drop_duplicates(),"acquisition/nuisance_matches.csv")
        roles=[]
        for b in self.blocks:
            for nm in ["train","cal","threshold","test"]:
                roles.extend(dict(fold=b["fold"],role=nm,object_id=self.h.index[i],available_mjd=self.h.available_mjd.iloc[i]) for i in b[nm])
        csv(pd.DataFrame(roles),"chronology/roles.csv.gz")
        self.deploy(rec)
    def deploy(self,rec):
        b=self.blocks[-1];model=Routed().fit(self.D,b,rec)
        cal,threshold=calibration_for(model,self.D,b)
        dest=ROOT/"deployment";dest.mkdir(exist_ok=True)
        tmp=dest/"model.tmp";joblib.dump(dict(model=model,cal=cal,threshold=threshold,legacy_columns=self.D.bank["legacy_columns"]),tmp,compress=2);tmp.replace(dest/"model.joblib")
        save_json("deployment/identity.json",dict(recipe=asdict(rec),train=list(self.h.index[model.train]),cal=list(self.h.index[b["cal"]]),
                    threshold_parents=list(self.h.index[b["threshold"]]),threshold=threshold,temperature=cal["temp"],
                    bias=cal["bias"].tolist(),target=cal["target"].tolist(),model_sha256=sha(dest/"model.joblib")))
        for sample in ["future","prospective"]:
            ix=np.flatnonzero(self.h["sample"].eq(sample))
            if len(ix):
                p,d,r=infer(model,self.D,ix,cal,threshold);t=prediction_frame(self.h,ix,p,d,r)
            else:t=pd.DataFrame(columns=["object_id","parent",*CL,"decision","route","S_m","Q_D","Q_U"])
            csv(t.drop(columns=["truth","subtype"],errors="ignore"),"sealed/"+sample+".csv.gz")
        # Freeze both outputs and all numerical inputs before opening any prospective spectroscopy.
        files=[dest/"model.joblib",dest/"identity.json",ROOT/"protocol/design.json",ROOT/"lineage/parents.csv",
            CACHE/"visits.joblib",CACHE/"physics.joblib",CACHE/"posterior.joblib",*list((ROOT/"sealed").glob("*.gz")),
            *list((ROOT/"prospective").glob("*/roster.csv")),ROOT/"chronology/admission.csv",ROOT/"chronology/roles.csv.gz"]
        files.extend(Path("scripts").glob("v99_*.py"))
        if Path("scripts/predict_ztf_v99.py").exists():files.append(Path("scripts/predict_ztf_v99.py"))
        jsonfile(ROOT/"deployment/forecast_seal.json",{str(p):sha(p) for p in files},immutable=True)

if __name__=="__main__":Study(data()).run()
