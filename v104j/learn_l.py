"""Build competing-class experts. No outer calibration, threshold or test labels are used."""
from base_l import *
from sklearn.model_selection import StratifiedKFold
# anchor, proposed measurements, fractional reliability (all in observer frame)
channels={
 'context':('brightness','brightness snr span n ng n_det dust','snr'),
 'shape':('ratio','ratio tpeak phase_sd edge lag span','phase_sd'),
 'color':('c0','c0 phase offset e0 c_peak','w_col'),
 'change':('dc','dc dg dr gap dc_phase err_dc diff','w_evo'),
 'green':('s_g','s_g se_g span','w_g'),
 'red':('s_r','s_r se_r span','w_r'),
 'joint':('j_rate','j_rate j_color overlap j_err j_cerr','w_evol')}
heads=['CC_Ia','Ibc_II','Ibc_Ia']
def fraction(v,col):
    a=v[col].to_numpy(float)
    if col=='snr':a=a*a/(a*a+25)
    if col=='phase_sd':a=1/(1+(a/10)**2)
    if col=='w_evol':a=np.sqrt(a*v.w_hue.to_numpy())
    return np.nan_to_num(a,nan=0.).clip(0,1)
def design(x,ids,prune):
    keep=[]
    for j in range(x.shape[1]):
        t=x[ids,j];valid=np.isfinite(t)
        if valid.sum()<max(4,len(t)*(.05 if prune else 0)) or np.ptp(t[valid])<=1e-10:continue
        if prune:
            dup=False
            for k in keep:
                u=x[ids,k];m=valid&np.isfinite(u)
                if sum(m)>=max(20,.8*sum(valid)) and np.ptp(u[m])>0 and np.ptp(t[m])>0 and abs(np.corrcoef(t[m],u[m])[0,1])>.95:
                    dup=True;break
            if dup:continue
        keep.append(j)
    cols=x[:,keep].copy()
    if keep:
        med=np.nanmedian(cols[ids],axis=0)
        cols=np.where(np.isfinite(cols),cols,med)
    return cols.astype('f'),keep
def forest(seed,n=40,leaf=8):
    return ExtraTreesClassifier(n_estimators=n,min_samples_leaf=leaf,class_weight='balanced',random_state=seed,n_jobs=1,max_features=1.)
def center(x):return np.log((x+.02)/(1.02-x))
def pq(a,b):
    return np.column_stack((1-a,a*(1-b),a*b))
def train(k,h,y,sp,d,seed,ar,inventory,rel):
    tr,ca,th,te=roles(h,k);p=h[sp];m=len(p);n=len(tr)
    assert len(set(h.parent.iloc[tr]))==n
    assert all(not set(h.parent.iloc[tr]).intersection(h.parent.iloc[r]) for r in (ca,th,te))
    # Inner scores for a parent and its three replicas come from exactly the same held-out split.
    v=pd.concat([d[tag].iloc[tr] for tag in ['H','degrade','missing','weather']]+[d[a].loc[p.index] for a in ar],ignore_index=True)
    N=len(v)-4*n
    lab=y[tr]
    splits=list(StratifiedKFold(3,shuffle=True,random_state=184+k).split(tr,lab))
    for j,(u,w) in enumerate(splits):
        assert not set(h.parent.iloc[tr[u]]).intersection(h.parent.iloc[tr[w]])
    evid=np.zeros((2,N,3,len(channels)),'f');confidence=np.zeros_like(evid)
    alpha=np.zeros((2,3,len(channels)))
    for g,(name,(anchor,names,err)) in enumerate(channels.items()):
        x=v[names.split()].to_numpy(float);avail=np.isfinite(v[anchor].to_numpy(float))
        use=avail[4*n:];r=fraction(v.iloc[4*n:],err)
        for b,head in enumerate(heads):
            inc,t=tasks(lab,b);ok=inc&avail[:n]
            out=np.zeros((2,4,n));pred=np.zeros((2,3,N))
            for j,(u,w) in enumerate(splits):
                ii=u[ok[u]];eval_ids=np.r_[np.concatenate([w+l*n for l in range(4)]),np.arange(4*n,len(v))]
                assert not np.isin(ii,eval_ids).any()
                memo={}
                for pr in [0,1]:
                    X,cols=design(x,ii,pr)
                    inventory.append(dict(seed=seed,fold=k,head=head,channel=name,inner=j,selection=pr,fit=len(ii),positive=sum(t[ii]),columns=' '.join(names.split()[a] for a in cols)))
                    if not cols or min(sum(t[ii]),sum(~t[ii]))<4:continue
                    if tuple(cols) not in memo:
                        model=forest(seed+100*k+10*g+j).fit(X[ii],t[ii])
                        memo[tuple(cols)]=center(model.predict_proba(X[eval_ids])[:,1])
                    raw=memo[tuple(cols)]
                    out[pr][:,w]=raw[:4*len(w)].reshape(4,-1)
                    pred[pr,j]=raw[4*len(w):]
            for pr in [0,1]:
                clean=out[pr,0,ok]
                if min(sum(t[ok]),sum(~t[ok]))<5 or not np.std(clean)>.001:continue
                mu=clean.mean();sd=max(.15,clean.std());scores=[];counts=[]
                for l in range(4):
                    mask=inc&avail[l*n:(l+1)*n]
                    counts.append(min(sum(t[mask]),sum(~t[mask])))
                    scores.append(roc_auc_score(t[mask],out[pr,l,mask]) if counts[-1]>=5 else .5)
                a=max(0.,min(scores)-.5)*np.sqrt(np.mean(avail[:n][inc]))
                alpha[pr,b,g]=a if pr else 1.
                s=(pred[pr]-mu)/sd
                evid[pr,:,b,g]=np.where(use,np.clip(s.mean(0),-3,3),0)
                confidence[pr,:,b,g]=use*r/(1+np.var(s,axis=0))
                rel.append(dict(seed=seed,fold=k,head=head,channel=name,selection=pr,min_support=min(counts),n=sum(ok),n_pos=sum(ok&t),native=scores[0],noise=scores[1],missing=scores[2],weather=scores[3],weight=alpha[pr,b,g]))
    # Same inputs and tree settings for unanchored comparisons. Two binary fits vs a 3-class fit.
    cols=list(dict.fromkeys(a for _,s,_ in channels.values() for a in s.split()))
    X,_=design(v[cols].to_numpy(float),np.arange(n),False)
    flat=forest(seed+k,96).fit(X[:n],lab).predict_proba(X[4*n:])
    a=[]
    for b in (0,1):
        inc,t=tasks(lab,b)
        a.append(forest(seed+k,96).fit(X[:n][inc],t[inc]).predict_proba(X[4*n:])[:,1])
    np.savez_compressed(D/f'e{seed}_{k}.npz',ids=p.index.to_numpy(str),arms=ar,alpha=alpha,
        evidence=evid,confidence=confidence,flat=flat,hier=pq(*a),training=h.index[tr].to_numpy(str))
    print('seed',seed,'fold',k,'active groups per head',np.sum(alpha[1]>0,axis=1),flush=True)
def run():
    h,y,sp,_,_,_,d=hostfree();inventory=[];rel=[]
    for seed in [407,913]:
        for k in range(5):
            train(k,h,y,sp,d,seed,ARMS if seed==407 else ['H'],inventory,rel)
        table(inventory,'features');table(rel,'reliability')
if __name__=='__main__':run()
