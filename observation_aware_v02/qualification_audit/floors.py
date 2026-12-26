"""Exact subtype count sensitivity conditional on the number of positive arrivals."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import poisson, nbinom, multinomial
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from qualification_audit.windows import ratios, FLOORS
from screen import save, pd


def probability(n, weights, random_mix=False):
    weights = np.asarray(weights,float)
    assert n >= 1 and weights.shape==FLOORS.shape and (weights>0).all()
    if n < sum(FLOORS):
        return 0.
    if random_mix:
        # Independent negative binomials conditioned on their sum give a
        # Dirichlet-multinomial. Choose p to put the total's mean at n.
        p = weights.sum()/(weights.sum()+n)
        dist, total = nbinom(weights[:,None],p), nbinom(weights.sum(),p)
    else:
        dist, total = poisson(n*weights[:,None]/weights.sum()), poisson(n)
    index = np.arange(n+1)
    probs = dist.pmf(index)
    probs[index[None,:]<FLOORS[:,None]]=0.
    joint = np.ones(1)
    for col in probs:
        joint = np.convolve(joint,col)[:n+1]
    prob = joint[n]/total.pmf(n)
    assert 0 <= prob <= 1+1e-10
    return min(1.,prob)


def run(folder):
    counts = ratios().sum().to_numpy()
    rows=[]
    for label,weights,uncertain in [("protocol",FLOORS,False),
            ("historical_quality_labels",counts,False),("historical_Jeffreys",counts+.5,True)]:
        for n in [100,120,150,180,220,300,500,750,1000]:
            prob = probability(n,weights,uncertain)
            if n==100 and not uncertain:
                assert np.isclose(prob,multinomial.pmf(FLOORS,n,weights/weights.sum()),rtol=1e-11,atol=0)
            rows.append(dict(mix=label,positive_arrivals=n,all_floors=prob))
    data=pd.DataFrame(rows)
    assert data.groupby("mix").all_floors.diff().dropna().ge(-1.e-10).all()
    folder.mkdir()
    save(folder/"conditional.csv",data)
    print(data.query("positive_arrivals in [100,180,750]").to_string(index=False))


if __name__=="__main__":
    run(Path(sys.argv[1]))
