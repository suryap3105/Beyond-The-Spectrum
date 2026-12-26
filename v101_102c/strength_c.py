"""Sensitivity to TNS mirror support and individual Ibc parents. Diagnostic only."""
from refit_c import *
def run():
    M.init();ev=df(R/'reconciled.csv').loc[M.h.index]
    weak=ev.index[ev.verdict.ne('same_type')]
    cut=df(R/'holds.csv').index
    train=df(R/'primary_training.csv')
    skip={'corroborated':weak,'no_log_only':weak.union(M.h.index[M.h.evidence.eq('dated_log')])}
    for k,w in train[train.truth=='Ibc'].iterrows():skip['omit_'+w.parent]=cut.union([k])
    kept=train[~train.index.isin(weak)]
    kept.to_csv(R/'corroborated_training.csv')
    q=U.read(R/'primary_training.npz');assert np.array_equal(q['ids'],train.index)
    j=train.index.isin(kept.index)
    out={k:v[j] for k,v in q.items() if k in ('ids','role','delayed','parents','truth')}
    for k in ['x','z']:out[k]=q[k][:,j]
    for k in ['base','full','limits']:
        ix=q[k+'_offsets'];seq=[q[k][ix[i]:ix[i+1]] for i in np.flatnonzero(j)]
        out[k]=np.vstack(seq);out[k+'_offsets']=np.cumsum([0]+list(map(len,seq)))
    U.write(R/'corroborated_training.npz',**out)
    def one(k):
        a=U.read(D/f'f{k:02}.npz');ix=a['corrected_test'];ix=ix[ix<N]
        preds={};log=[]
        for name,oids in skip.items():
            bad=M.h.index.get_indexer(oids);assert min(bad)>=0
            s={r:a['corrected_'+r] for r in ['train','cal','cut','test']}
            for r in ['train','cal','cut']:s[r]=s[r][~np.isin(s[r],N+bad)]
            tr=s['train'];order=np.r_[s['cal'],s['cut'],s['test']]
            model=W.learn(tr,M.xx[1],M.zz[1],K.seed(k))
            raw=W.G.heads(model,M.xx[1][order],M.zz[1][order],False)
            for pol,p in raw.items():
                key=pol+'__'+name;v,c,t=W.score(p,s)
                preds[key]=v[:len(ix)]
                log.append(dict(rep=k,key=key,n_train=sum(tr>=N),Ibc=sum((tr>=N)&(W.y[tr]==2)),n_cut=sum(s['cut']>=N),n_cal=sum(s['cal']>=N),**t))
        print('Fold',k,flush=True);return ix,preds,log
    rows=[];scores={};metrics=[]
    with ThreadPoolExecutor(2) as pool:
        for ix,preds,log in pool.map(one,range(5)):
            rows+=log
            for key,v in preds.items():scores.setdefault(key,np.full((N,4),np.nan))[ix]=v
    for group in ('sparse','combined'):
        j=K.group_masks()[group]
        for key,v in scores.items():
            assert np.isfinite(v).all()
            metrics.append(dict(group=group,key=key,**U.metric(K.y[j],v[j])))
    U.write(R/'sensitivity.npz',ids=K.ids[:N],**scores)
    pd.DataFrame(rows).to_csv(R/'sensitivity_cuts.csv',index=False)
    pd.DataFrame(metrics).to_csv(R/'sensitivity.csv',index=False)
    print(pd.DataFrame(metrics).query("group=='sparse'")[['key','TP','FP','AP','gates']].round(4).to_string(index=False))
if __name__=='__main__':run()
