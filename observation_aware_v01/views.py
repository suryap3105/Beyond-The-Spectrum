"""Create deterministic simulated parents using screened observation schedules."""
from pathlib import Path
import hashlib, os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:
    os.environ[key]="1"
import pandas as pd
import numpy as np
from network import flux,posterior,support,validate

ROOT=Path(__file__).resolve().parent
KINDS=["Ia","peculiar_Ia","II","Ib","Ic","Ic_BL"]
VIEWS=["dense","matched","early_gap","late_gap","shallow","irregular"]
FIXED=["DESIGN.md","intake.py","sdss.py","network.py","views.py","intake/screen.csv","intake/sdss_screen.csv",
       "intake/visits.csv","intake/sdss_visits.csv","intake/inputs.json","intake/sdss_inputs.json"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def templates():
    for j,prefix in enumerate(["sdss_",""]):
        d=pd.read_csv(ROOT/"intake"/(prefix+"screen.csv"),dtype={"block":str})
        v=pd.read_csv(ROOT/"intake"/(prefix+"visits.csv"))
        for e in d.loc[d.status=="development_only"].itertuples():
            z=v[v.oid==e.oid]
            data=np.c_[z.day,z.band.eq("r").astype(int),z.flux,z.sigma,z.detected,np.full(len(z),j)]
            validate(data)
            yield e,data


def simulate(rng,template,index):
    # Parameter values are synthetic design assumptions, never estimated from class labels.
    rise,duration,fall,colour=[(6,12,19,.13),(8,17,22,-.03),(6,50,43,-.05),
                               (7,21,28,-.14),(6,19,25,-.12),(6,16,22,-.18)][index]
    sigma=np.median(template[:,3])
    p=np.array([np.log(sigma*rng.uniform(7,42)),rng.uniform(-3,12),np.log(rise),np.log(duration),
                -1.,np.log(fall),colour,-2.,-.25,-4.])
    p+=rng.normal(size=10)*[.2,1,.27,.34,.6,.32,.18,2,.18,.2]
    t=np.repeat(np.arange(0.,91,2),2)
    dense=np.c_[t,np.tile([0,1],len(t)//2),np.zeros(len(t)),np.full(len(t),sigma),
                np.zeros(len(t)),np.full(len(t),template[0,5])]
    phase=rng.uniform(0,2*np.pi)
    def realize(v):
        true=flux(p,v[:,0],v[:,1])
        true*=1+.06*np.sin(v[:,0]/6+phase)
        v[:,2]=true+rng.normal(size=len(v))*v[:,3]
        v[:,4]=v[:,2]>=3*v[:,3]
        return v
    dense=realize(dense)
    paired=realize(template.copy())
    # Keep the surviving measurements, including signed low-SNR forced fluxes.
    def subset(mask):
        return paired[mask] if mask.any() else paired
    shallow=paired.copy()
    shallow[:,2]+=rng.normal(size=len(paired))*np.sqrt(3)*paired[:,3]
    shallow[:,3]*=2
    shallow[:,4]=shallow[:,2]>=3*shallow[:,3]
    return [dense,paired,subset(paired[:,0]>=12),subset(paired[:,0]<=30),shallow,
            subset((paired[:,1]==0)==((paired[:,0]//6)%2==0))]


def build(out):
    import json
    out.mkdir()
    (out/"design.json").write_text(json.dumps({k:digest(ROOT/k) for k in FIXED},indent=2),encoding="utf8")
    rng=np.random.default_rng(131)
    metadata,visits,features,draws=[],[],[],[]
    def save(oid,kind,name,obs,source):
        validate(obs)
        row=len(metadata)
        metadata.append(dict(oid=oid,donor=e.oid,block=e.block,subtype=kind,view=name,source=source,
                            survey="CSP-I" if obs[0,5] else "SDSS-II",era=e.era,start=len(visits),length=len(obs)))
        features.append(support(obs))
        visits.extend(obs)
        # Posterior features are used only for the actual measured cadence.
        if name=="matched":
            p,ok=posterior(obs,797+row)
            metadata[-1].update(posterior=len(draws),fit_ok=int(ok))
            draws.append(p)
    for i,(e,v) in enumerate(templates()):
        for k,kind in enumerate(KINDS):
            for name,x in zip(VIEWS,simulate(rng,v,k)):
                save("sim"+str(6*i+k),kind,name,x,"simulated")
        save(e.oid,e.subtype,"matched",v,"public_control")
        if not i%25:print("donors",i,flush=True)
    pd.DataFrame(metadata).to_csv(out/"roster.csv",index=False)
    np.savez_compressed(out/"arrays.npz",visits=visits,draws=draws,support=features)
    print("records",len(metadata),"posteriors",len(draws))


if __name__=="__main__":
    import sys
    build(Path(sys.argv[1]))
