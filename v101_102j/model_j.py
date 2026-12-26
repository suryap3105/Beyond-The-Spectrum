"""Incremental residual tests. Preserve the class model, original support, roles and thresholds."""
from views_j import *
from scipy.special import softmax,expit
from scipy.optimize import minimize_scalar
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.mixture import GaussianMixture
NU='n ng n_det span snr brightness dust npair exact e0 e1 gap offset'
INIT=NU+' c0'
RATE=INIT+' c1 dg dr err_g err_r dc err_dc diff err_diff dc_snr'
SHAPE=' tpeak phase_sd ratio lag edge'
PHASE=RATE+SHAPE+' phase c_peak dc_phase curve err_curve'
FAM={'coverage':NU,'initial':INIT,'rates':RATE,'phase_only':NU+SHAPE,'B':PHASE,'slope_only':NU+' dc err_dc dc_snr','A':'lfni lv','mass':'lfni lv lm','diffusion':'lfni lv ld','uncertainty':'lfni lv sd_lfni sd_lv sd_age ess unphysical'}
def expert(a,tr,y,c,mode):
    use=tr[y[tr]!=1-c]
    lab=y[use]==2;cols=FAM[mode].split()
    mat=a[cols].astype(float);X=mat.fillna(mat.iloc[use].median()).fillna(0).to_numpy()
    if mode in ('A','mass','diffusion'):
        md=GaussianMixture(2,n_init=8,max_iter=400,random_state=713).fit(X[use])
        p=md.predict_proba(X)[:,1]
        if np.mean(p[use][lab])<np.mean(p[use][~lab]):p=1-p
        s=np.log((p+.01)/(1.01-p))
    else:
        md=ExtraTreesClassifier(n_estimators=144,min_samples_leaf=10,max_features=.7,class_weight='balanced',random_state=713,n_jobs=1).fit(X[use],lab)
        p=md.predict_proba(X)[:,1];s=np.log((p+.01)/(1.01-p))
    return np.clip((s-s[use].mean())/max(.1,s[use].std()),-3,3)
def adjust(p,s,y,mask):
    def fun(b):
        lp=np.log(p[mask].clip(1e-12));lp[:,:2]-=b*s[mask]
        return -np.log(softmax(lp,axis=1)[np.arange(len(lp)),y[mask]].clip(1e-12)).sum()+8*b*b
    fit=minimize_scalar(fun,bounds=(0,.6),method='bounded')
    return fit.x if fit.fun<fun(0)-1e-7 else 0.
def run():
    lock();h,y,sp,ref=load();p=h[sp];t=y[sp]
    z=np.load(D/'frozen.npz');assert np.array_equal(z['ids'],p.index)
    visits=csv('visits');Ixs={arm:f.set_index('oid').loc[p.index].idx.to_numpy() for arm,f in visits.groupby('arm')}
    a=csv('colors');a=a[a.arm!='dense'].merge(csv('grid'),on=['oid','arm'],validate='1:1')
    main=a[a.arm=='H'].set_index('oid').loc[h.index]
    frames={k:v.set_index('oid').loc[p.index] for k,v in a[a['sparse']].groupby('arm')}
    for tag in ['early','late','dustshift','dilation']:
        g=frames['H'].copy()
        if tag in ['early','late']:
            dt=3 if tag=='late' else -3
            g.tpeak+=dt;g.phase-=dt;g.c_peak=(g.c0-g.phase*g.dc).where((-g.phase>=0)&(-g.phase<=g.gap))
            g.dc_phase=g.dc*np.tanh((g.phase+.5*g.gap)/np.hypot(5,g.phase_sd))
        if tag=='dustshift':g[['c0','c1','c_peak']]+=.15
        if tag=='dilation':
            g[['dc','dg','dr','err_dc','err_g','err_r','diff','err_diff','dc_phase']]*=1.1
            g[['curve','err_curve']]*=1.21
            g[['tpeak','lag','phase','phase_sd','gap']]/=1.1
        frames[tag]=g;Ixs[tag]=Ixs['H']
    assert next(iter(frames))=='H'
    allx=pd.concat([main,*frames.values()],ignore_index=True)
    out={};audit=[];raw={}
    for k in range(5):
        tr,ca,th,ix=roles(h,k)
        te=p.fold.to_numpy()==k;cal=p.index.isin(h.index[ca])
        assert not (te&cal).any() and not p.index[te].isin(h.index[tr]).any()
        for mode in ['base']+list(FAM):
            if mode=='base':s=np.zeros((len(frames),len(p),2))
            else:
                f=np.column_stack([expert(allx,tr,y,c,mode) for c in [0,1]])
                s=f[len(h):].reshape(len(frames),len(p),2)
            for j,arm in enumerate(frames):
                if mode not in ['base','A','B'] and arm not in ['H','pair','mono']:continue
                if arm not in ARMS and mode!='B':continue
                idx=Ixs[arm];ok=idx>=0
                prob=z['p'+str(k)][idx]
                if arm=='H':
                    coef=adjust(prob,s[j],t,cal&ok) if mode!='base' else 0.
                    audit.append(dict(fold=k,mode=mode,coef=coef,training=len(tr),training_ibc=sum(y[tr]==2),cal=sum(cal&ok),cal_ibc=sum(cal&ok&(t==2)),test=sum(te)))
                key=arm+'__'+mode
                logits=np.log(prob.clip(1e-12));logits[:,:2]-=coef*s[j]
                pred=softmax(logits,axis=1) if coef else prob
                out.setdefault(key,np.tile([np.nan]*3+[-1],(len(p),1)))[te&ok]=decide(pred[te&ok],z['cut'+str(k)])
                raw.setdefault(key,np.zeros((len(p),2)))[te]=s[j][te]
        print(k,flush=True)
    np.testing.assert_allclose(out['H__base'],np.load(I/'timing.npz')[MAIN],equal_nan=True,atol=1.e-8)
    table(audit,'roles');np.savez_compressed(D/'pred.npz',ids=p.index.to_numpy(str),**out)
    np.savez_compressed(D/'experts.npz',ids=p.index.to_numpy(str),**raw)
if __name__=='__main__':run()
