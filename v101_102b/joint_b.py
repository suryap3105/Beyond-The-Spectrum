"""Additional matched comparison under the recovered V10.2A inputs. No model selection here."""
from assess_b import *
def run():
    M.init()
    a=U.read(AR/'features.npz')
    assert np.array_equal(a['ids'][:N],K.ids[:N])
    old=U.read(AR/'heldout.npz')
    # All previous training, calibration, cutoff and held-out parents see the same recovered data.
    x=M.xx[1].copy();x[:N]=a['x'][2,:N]
    z=M.zz[1].copy();z[:N]=a['z'][2,:N]
    models={};rules=[];cfg=['baseline','trained','complete','extended']
    for k in range(5):
        cache={}
        for arm in cfg:
            s=M.role(k,SPEC[arm]);tr=s['train']
            if tr.tobytes() not in cache:cache[tr.tobytes()]=W.learn(tr,x,z,K.seed(k))
            order=np.r_[s['cal'],s['cut'],s['test']]
            raw=W.G.heads(cache[tr.tobytes()],x[order],z[order],False)
            j=s['test'][s['test']<N]
            for pol,p in raw.items():
                out,c,r=W.score(p,s);key=pol+'__'+arm
                rules.append(dict(fold=k,key=key,**r))
                models.setdefault(key,np.full((N,4),np.nan))[j]=out[:len(j)]
                if arm=='baseline':np.testing.assert_allclose(out[:len(j)],old[pol+'__information'][j],atol=1e-9,rtol=0)
    for pol in POLS:models[pol+'__fixed']=old[pol+'__fixed_full']
    U.write(R/'joint.npz',ids=K.ids[:N],**models)
    m=[];rows=[]
    for group in ['sparse','combined']:
        j=K.group_masks()[group]
        for key,v in models.items():
            assert np.isfinite(v).all()
            m.append(dict(group=group,key=key,**detail(K.y[j],v[j])))
        for pol in POLS:
            keys=[pol+'__'+arm for arm in cfg]
            for lst in [keys,[pol+'__fixed']+keys]:
                rows+=U.H.draws(K.y,models,j,group,lst,False)
    pd.DataFrame(m).to_csv(R/'joint_metrics.csv',index=False)
    pd.DataFrame(rules).to_csv(R/'joint_cuts.csv',index=False)
    pd.DataFrame(rows).to_csv(R/'joint_paired.csv',index=False)
    print(pd.DataFrame(m).query("group=='sparse'")[['key','TP','FP','AP','low','loss','gates']].round(4).to_string(index=False))
if __name__=='__main__':run()
