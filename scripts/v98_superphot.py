"""Independently check the accelerated likelihood against the paper release and score its archived models."""
import argparse
import hashlib
import pickle
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.stats import truncnorm
from scipy.special import ndtri
from v98_posterior import DEST,likelihood,parameters,prepare,transform_args
from v98_protocol import CACHE, FIVE, OLD, ROOT, SEED, csv


def literal():
    from superphot_plus.lightcurve import Lightcurve
    from superphot_plus.samplers.dynesty_sampler import DynestySampler
    from superphot_plus.surveys.surveys import Survey
    from superphot_plus.utils import calculate_chi_squareds, calculate_log_likelihood
    h=pd.read_csv(ROOT/"lineage/parents.csv").query("sample=='development' and eligible").set_index("object_id")
    curves=joblib.load(CACHE/"curves.joblib")
    rows=[]
    for family in FIVE:
        selected=sorted(h.index[h.five.eq(family)],key=lambda s:hashlib.sha256(s.encode()).digest())[0]
        r=h.loc[selected];t,g,f,e,maximum=prepare(curves[selected]["full"],r.MWEBV)
        bands=np.where(g,"g","r")
        curve=Lightcurve(t,f,e,bands,name=selected)
        priors=Survey.ZTF().priors
        if not np.array_equal(parameters(),priors.to_numpy()):raise ValueError("Native fit prior mismatch")
        pa=parameters().copy(); mu,std,lo,span=transform_args(t,g,f,e)
        unit=np.random.default_rng(SEED).uniform(.001,.999,(100,14))
        a,b=(pa[:,0]-mu)/std,(pa[:,1]-mu)/std
        prior_error=np.max(abs(mu+std*ndtri(lo+unit*span)-truncnorm.ppf(unit,a,b,loc=mu,scale=std)))
        p=CACHE/"literal"/(selected+".npz");p.parent.mkdir(exist_ok=True)
        if not p.exists():
            official=DynestySampler().run_single_curve(curve,priors,rstate=np.random.default_rng(SEED))
            np.savez_compressed(p,samples=official.samples[::max(1,len(official.samples)//128)])
        draws=np.load(p)["samples"]
        prob_delta=[];chi_delta=[]
        for row in draws[:32]:
            theta=row[:14]
            prob_delta.append(abs(likelihood(theta,t,g,f,e,maximum)-calculate_log_likelihood(theta,curve,priors.ordered_bands,"r")))
            chi_delta.append(abs(likelihood(theta,t,g,f,e,maximum,True)-row[-1]))
        if not np.allclose([max(prob_delta),max(chi_delta),prior_error],0,atol=1e-7):raise ValueError("Original sampler equivalence failure")
        rows.append(dict(object_id=selected,five=family,native_draws=len(draws),prior_error=prior_error,
                         log_likelihood_error=max(prob_delta),chi_squared_error=max(chi_delta)))
        csv(pd.DataFrame(rows),"baseline_reproduction/literal_sampler_checks.csv")
        print("literal sampler",family,flush=True)


def released():
    from v98_fit import sp_features
    from v97_ztf_score import release_files,stats
    h=pd.read_csv(ROOT/"lineage/parents.csv").set_index("object_id")
    records=[];summaries=[]
    for regime,path,_ in release_files():
        name="model_z_0" if regime=="full" else "model_0"
        prob=pd.read_csv(path).set_index("Name")
        # Only the released model's own held-out fold may be interpreted as
        # development evaluation. Fresh parents are disjoint from its training set.
        ids=list(h.index[h["sample"].eq("future")])+list(h.index.intersection(prob.index[prob.Fold.eq(0)]))
        cfg=yaml.safe_load((CACHE/"release"/(name+".yaml")).read_text())
        checksum={"model_0":"e7959d16b0bf600545ee86c26ae2dacd","model_z_0":"5eccf92cd3f134c388673b8e9b320557"}[name]
        blob=(CACHE/"release"/(name+".pt")).read_bytes()
        if hashlib.md5(blob).hexdigest()!=checksum:raise ValueError("Changed archive classifier")
        model=load_estimator(blob)
        arrays=[];keys=[]
        for oid in ids:
            f=DEST/(oid+".npz")
            if not f.exists():continue
            with np.load(f) as d:
                if d["median_chisq"]>1.2:continue
                features=sp_features(d["draws"],d["max_flux"],h.at[oid,"redshift"] if regime=="full" else None)
                if not np.isfinite(features).all():continue
                arrays.append((features-np.asarray(cfg["normalization_means"]))/np.asarray(cfg["normalization_stddevs"]))
                keys.append(oid)
        # The paper's serialized Booster stores original labels and native tree order.
        values=model.predict_proba(np.vstack(arrays),num_threads=1)
        offsets=np.r_[0,np.cumsum([len(a) for a in arrays])]
        forecast=np.stack([values[i:j].mean(0) for i,j in zip(offsets,offsets[1:])])
        tab=pd.DataFrame(forecast,index=keys,columns=FIVE)
        tab["sample"]=h.loc[keys,"sample"];tab["five"]=h.loc[keys,"five"]
        dev=tab[tab["sample"].eq("development")]
        y=dev.five.map(FIVE.index).to_numpy()
        src=prob.loc[dev.index,["pSNIa","pSNII","pSNIIn","pSLSNI","pSNIbc"]].to_numpy()
        summaries.extend([dict(view=regime,model=k,**stats(y,p,FIVE)) for k,p in [("released on native refits",dev[FIVE].values),("released probabilities",src)]])
        records.append(tab.rename_axis("object_id").reset_index().assign(regime=regime))
    csv(pd.concat(records),"sealed_forecasts/published_fold0_native.csv.gz")
    csv(pd.DataFrame(summaries),"baseline_reproduction/published_fold0_native.csv")


def load_estimator(blob):
    # The archive wrapper carries training-only module references. Its fitted sklearn
    # estimator contains the complete actual tree ensemble. Preserve that estimator.
    from io import BytesIO
    class Metadata:
        pass
    class Reader(pickle.Unpickler):
        def find_class(self,module,name):
            if module.startswith("superphot_plus."):return Metadata
            return super().find_class(module,name)
    return Reader(BytesIO(blob)).load().best_model


if __name__=="__main__":
    for mode in sys.argv[1:]:{"literal":literal,"released":released}[mode]()
