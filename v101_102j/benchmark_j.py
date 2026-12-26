"""Independent implementation of the released two-dimensional unsupervised benchmark."""
from decode_j import *
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold
from scipy.special import expit
def table(rows,k):
    d=pd.DataFrame(rows);d.to_csv(D/(k+'.csv'),index=False);return d
def getdata(mode):
    rows=[]
    for k in ('ia','ibc'):
        for s in objects(mode,k):
            q=s['ibc_fit']
            row={j:float(q[j]) for j in ['fni','vej','mej','fni_err','vej_err','mej_err','texp','texp_err','chisq','ndof','redshift']}
            rows.append(dict(success=bool(q['success']),oid=str(s['name']),mode=mode,y=int(k=='ibc'),subtype=s['true_class'],true_z=s['true_redshift'],n=s['lc'].state[0]['time'].state[1][0],**row))
    a=pd.DataFrame(rows)
    assert (a[['fni','vej','mej']]>0).all().all()
    return a
def matrix(a):
    return np.log10(np.column_stack([a.fni,a.vej,a.mej,np.sqrt(2*.1*a.mej*1.98847e33/(13.7*2.99792458e10*a.vej*1e5))/86400]))
def em(x):
    # Collapse identical starting partitions, retaining seed multiplicity in the audit.
    starts={}
    for seed in range(30):
        label=KMeans(2,n_init=1,random_state=seed).fit_predict(x)
        flag=label==label[0];starts.setdefault(flag.tobytes(),flag.astype(float))
    g=np.array(list(starts.values()));u,v=x.T
    basis=np.column_stack([u,v,u*u,v*v,u*v])
    def step(w,initial):
        total=w.sum(axis=1);a,b,c,d,e=(w@basis/total[:,None]).T
        fac=total/(total-1) if initial else 1.
        c=(c-a*a)*fac+1.e-6;d=(d-b*b)*fac+1.e-6;e=(e-a*b)*fac
        det=c*d-e*e;assert (det>0).all()
        du=u[None]-a[:,None];dv=v[None]-b[:,None]
        return np.log(.5 if initial else total[:,None]/len(x))-.5*np.log(det[:,None])-(d[:,None]*du**2+c[:,None]*dv**2-2*e[:,None]*du*dv)/(2*det[:,None])
    for j in range(201):
        l,r=step(g,j==0),step(1-g,j==0)
        gamma=expit(l-r)
        if j==200:break
        g=gamma
    best=np.argmax(np.logaddexp(l,r).sum(axis=1))
    return gamma[best],len(starts)
def stats(y,s):
    alert=s>=.5;tp=int(sum(alert&(y==1)));fp=int(sum(alert&(y==0)))
    return dict(n=len(y),Ibc=int(y.sum()),TP=tp,FP=fp,precision=tp/max(1,tp+fp),recall=tp/y.sum(),accuracy=np.mean(y==alert),AUC=roc_auc_score(y,s),AP=average_precision_score(y,s))
def run():
    lock();out=[];checks=[];evidence=[]
    for mode in ['spec','phot','none']:
        a=getdata(mode);print(mode,len(a),sum(a.y),a.oid.nunique(),a.subtype.value_counts().to_dict(),flush=True)
        if mode=='spec':assert sum(a.y)==193 and len(a)==2623
        evidence.append(a)
        for ratio in np.linspace(.1,.5,9):
            pop=pd.concat([a[a.y==0].iloc[:int(a.y.sum()*(1-ratio)/ratio)],a[a.y==1]])
            x=matrix(pop)[:,:2];y=pop.y.to_numpy();s,n=em(x)
            # Paper-style component orientation is descriptive only. Never exported as classifier predictions.
            if np.mean((s>=.5)==y)<.5:s=1-s
            out.append(dict(mode=mode,ratio=ratio,unique_starts=n,**stats(y,s)))
        # Independent parent folds, orientation on training labels only.
        x=matrix(a);y=a.y.to_numpy()
        for name,cols in [('fni',[0]),('vej',[1]),('mass',[2]),('diffusion',[3]),('pair',[0,1]),('pair_mass',[0,1,2]),('pair_diffusion',[0,1,3])]:
            scores=np.zeros(len(a))
            for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=96).split(x,y,a.oid):
                m=GaussianMixture(2,n_init=5,random_state=27,max_iter=400).fit(x[tr][:,cols])
                pr=m.predict_proba(x[tr][:,cols])[:,1]
                col=int(pr[y[tr]==1].mean()>pr[y[tr]==0].mean())
                scores[te]=m.predict_proba(x[te][:,cols])[:,col]
            checks.append(dict(mode=mode,params=name,**stats(y,scores)))
        print(out[-9],out[-1],flush=True)
        table(evidence[0],'released_spec');table(out,'replication');table(checks,'released_grouped')
    table(pd.concat(evidence),'fitted')
if __name__=='__main__':run()
