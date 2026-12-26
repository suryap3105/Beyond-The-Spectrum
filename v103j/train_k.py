"""Keep evaluation identities fixed. Only the added pairwise specialists are refit."""
from base_k import *
CORE='n ng n_det span snr brightness dust npair c0 e0'
TREND='r_g r_r se_g se_r r_hue j_cerr r_evol j_err overlap'
SOFT=CORE+' r_evo err_dc '+TREND
REDUNDANT='diff err_diff dc_snr dc_phase curve err_curve c_peak ratio lag'
BASELESS=' '.join(c for c in PHASE.split() if c not in REDUNDANT.split())
CONFIG={'B':PHASE,'duplicate_out':PHASE.replace(' diff err_diff',''),'strip':BASELESS,'B_pruned':PHASE,'all_rates_out':CORE,
        'measured':CORE+' dc err_dc','by_precision':CORE+' rate_cut err_dc','by_signal':CORE+' rate_sig err_dc','soft_rate':CORE+' r_evo err_dc',
        'only_measured':PHASE,'only_signal':PHASE,'only_precise':PHASE,'gate_measured':PHASE,'gate_signal':PHASE,'gate_precise':PHASE,
        'compact':SOFT,'no_pair_rate':CORE+' '+TREND,'slopes':CORE+' r_g r_r se_g se_r','uncut':SOFT,
        'augmented':SOFT,'B_augmented':PHASE,'drop_g':CORE+' r_r se_r','drop_r':CORE+' r_g se_g',
        'no_colour':'n ng n_det span snr brightness dust r_g r_r se_g se_r','physical_only':'c0 r_evo r_g r_r r_hue r_evol',
        'matched_low':'n ng n_det span snr brightness dust','precise_joint':CORE+' r_g r_r se_g se_r r_hue j_cerr j_cut j_err overlap'}
PRUNE={'B_pruned','compact','augmented','no_pair_rate'}
def pick(mat,use,y,apply_filter):
    '''
    In order, require train support in both classes, then reject the later of two
    high-correlation channels using jointly observed training values only.
    '''
    cols=[];reasons={};f=mat.iloc[use]
    if not apply_filter:return list(mat),reasons
    support=f.notna().groupby(y[use]==2).mean().min()
    rho=f.corr(method='spearman',min_periods=max(35,round(.09*len(f))))
    for key in f:
        if support[key]<.10 or f[key].nunique()<2:reasons[key]='low_support';continue
        dup=[j for j in cols if abs(rho.at[key,j])>=.95]
        if dup:reasons[key]='linked_'+dup[0];continue
        cols.append(key)
    return cols,reasons
def matrices(h,sp):
    data=csv('features');t={arm:g.set_index('oid') for arm,g in data.groupby('arm')}
    aug=['H','degrade','missing','weather']
    a=pd.concat([t[k].loc[h.index] for k in aug]+[t[k].loc[h.index[sp]] for k in ARMS],ignore_index=True)
    a['j_cut']=a.j_rate.where(a.j_err<=.015)
    return a
def build(a,y,tr,c,name,cols,prune,augment,seed=713):
    use=tr[y[tr]!=1-c];lab=y[use]==2
    f=a[cols.split()].astype(float)
    cols,removed=pick(f,use,y,prune)
    mat=f[cols];center=mat.iloc[use].median()
    X=mat.fillna(center).fillna(0.).to_numpy()
    n=len(y);start=4*n
    info=dict(channels=len(cols),kept=' '.join(cols),removed=json.dumps(removed),train=len(use),ibc=sum(lab))
    if min(sum(lab),sum(~lab))<4:return np.zeros(len(a)-start),dict(info,fit=False)
    trainidx=use;target=lab;w=None
    if augment:
        trainidx=np.concatenate([use+i*n for i in range(4)]);target=np.tile(lab,4)
        w=np.repeat([.5,1/6,1/6,1/6],len(use));assert np.allclose(w.reshape(4,-1).sum(0),1.)
    md=ExtraTreesClassifier(n_estimators=144,min_samples_leaf=10,max_features=.7,class_weight='balanced',random_state=seed,n_jobs=1)
    md.fit(X[trainidx],target,sample_weight=w)
    p=md.predict_proba(np.vstack([X[use],X[start:]]))[:,1]
    s=np.log((p+.01)/(1.01-p));train=s[:len(use)]
    return np.clip((s[len(use):]-train.mean())/max(.1,train.std()),-3.,3.),dict(info,fit=True)
def run():
    h,y,sp,ref,z,ix=setup();a=matrices(h,sp)
    n=len(h);p=h[sp];t=y[sp];m=len(p);U=a.iloc[:n];W=a.iloc[4*n:]
    masks={'measured':'rate_any','signal':'rate_strong','precise':'rate_ok'}
    out={};raw={};audit=[];filters=[];prune=[];res=[]
    for k in range(5):
        tr,ca,th,te=roles(h,k);test=p.index.isin(h.index[te]);cal=p.index.isin(h.index[ca])
        assert not (test&cal).any()
        cache={}
        for mode,cols in CONFIG.items():
            row=mode.split('_')[-1] if mode.startswith(('only_','gate_')) else None
            use=tr[U[masks[row]].to_numpy()[tr]] if row else tr
            gate=W[masks[row]].to_numpy() if mode.startswith('gate_') else np.ones(len(W),bool)
            tag=(cols,row,mode in PRUNE,mode.endswith('augmented'))
            if tag not in cache:
                s=[];inf=[]
                for c in [0,1]:
                    v,info=build(a,y,use,c,mode,*[cols,tag[2],tag[3]])
                    s.append(v);inf.append(info)
                cache[tag]=np.column_stack(s),inf
            s,inf=cache[tag];mat=(s*gate[:,None]).reshape(len(ARMS),m,2)
            prune.extend(dict(fold=k,mode=mode,other=c,**info) for c,info in enumerate(inf))
            for j0,arm in enumerate(ARMS):
                valid=ix[arm]>=0
                prob=z['p'+str(k)][ix[arm]]
                if arm=='H':
                    beta=adjust(prob,mat[j0],t,cal&valid)
                    audit.append(dict(fold=k,mode=mode,parents=len(use),ibc=sum(y[use]==2),sparse=int(sp[use].sum()),sparse_ibc=sum((y[use]==2)&sp[use]),cal=sum(cal&valid),cal_ibc=sum(cal&valid&(t==2)),test=sum(test),active=sum(test&valid&gate[:m]),coef=beta))
                key=arm+'__'+mode
                keep=test&valid
                a0=apply(prob[keep],mat[j0][keep],beta,z['cut'+str(k)])
                record(out,key,m,keep,a0)
                if arm=='H':
                    raw.setdefault(mode,np.zeros((m,2)))[test]=mat[j0][test]
        print('rotation',k,'distinct fits',len(cache)*2,flush=True)
    old=np.load(J/'pred.npz')
    for arm in ARMS:
        key=arm+'__B';np.testing.assert_allclose(out[key],old[key],atol=1.e-8,equal_nan=True)
        out[arm+'__control']=old[arm+'__base']
    table(prune,'channels');table(audit,'fit_counts')
    np.savez_compressed(D/'pred.npz',ids=p.index.to_numpy(str),**out)
    np.savez_compressed(D/'residuals.npz',ids=p.index.to_numpy(str),**raw)
    print('Verified B and prediction identities for every condition')
if __name__=='__main__':run()
