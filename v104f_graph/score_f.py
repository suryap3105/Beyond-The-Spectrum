"""Identical cut rules per comparison and all original development gates."""
from base_f import *
sys.path.insert(0,str(ROOT/'v101_102d_replication'))
from common_d import U
def score():
    h,y,sp,ref=load()
    usable=ref[sp,3]>=0;ok=ref[:,3]>=0
    known=np.load(P/'cut_inputs.npz');preds={'actual':ref.copy()};pools={'actual':ref.copy()}
    trace=[];votes=[]
    for k in range(5):
        tr,ca,th,te=local_roles(h,sp,usable,k);idx=np.r_[ca,th,te];m=len(ca);r=m+len(th)
        srows=np.flatnonzero(sp);t=srows[te];pin=srows[th]
        assert np.array_equal(pin,np.sort(known['sid'+str(k)]))
        order=np.argsort(known['sid'+str(k)])
        f=np.vstack([known['sparse'+str(k)][order],ref[t,:3]])
        dense=known['dense'+str(k)];dt=known['id'+str(k)]
        dte=np.flatnonzero((h.fold.values==k)&~sp)
        v={'recut':f}
        for tag in ['graph','trees','extensions']:
            a=np.load(P/f'{tag}{k}.npz')
            assert np.array_equal(a['idx'],idx)
            v.update({s:a[s][m:] for s in a.files if s!='idx'})
        for label,name in [('net',MAIN),('et','flatET0'),('aware','tree_aware10')]:
            u=v[name]
            rare=u[:,2]/np.maximum(1-u[:,0],1e-12)
            v['retain_Ia_'+label]=np.c_[f[:,0],(1-f[:,0])*(1-rare),(1-f[:,0])*rare]
            v['mean_'+label]=(u+f)*.5
        np.testing.assert_allclose(v.pop('main_replace'),v['retain_Ia_net'],atol=1e-12)
        for key,w in v.items():
            if key not in preds:preds[key]=ref.copy();pools[key]=ref.copy()
            assert np.allclose(w.sum(1),1) and np.isfinite(w).all() and w.min()>-1e-9
            ths=w[:len(pin),2];p=w[len(pin):]
            for rule,yt,prob in [('sparse',y[pin],ths),('pooled',y[np.r_[pin,dt]],np.r_[ths,dense[:,2]])]:
                b=cutoff(yt,prob)
                oper=U.Z.operating(yt,prob)
                assert b==oper['cut'] and U.Z.feasible(yt,prob>=b)
                trace.append(dict(key=key,rule=rule,fold=k,closed=b>1,**oper))
                if rule=='sparse':preds[key][t]=decide(p,b)
                else:
                    pools[key][t]=decide(p,b)
                    pools[key][dte]=decide(ref[dte,:3],b)
            votes.append(dict(key=key,fold=k,argmax_Ibc=sum((y[t]==2)&(p.argmax(1)==2)),pos=sum(y[t]==2)))
    cut=save(trace,'cutoffs')
    save(votes,'votes')
    rows=[]
    for rule,data in [('sparse',preds),('pooled',pools)]:
        for key,w in data.items():
            assert np.array_equal(w[:,3]>=0,ok)
            if rule=='sparse':np.testing.assert_array_equal(w[~sp],ref[~sp])
            close=0 if key=='actual' else int(cut[(cut.key==key)&(cut.rule==rule)].closed.sum())
            for cohort,mask in [('sparse',sp),('combined',np.ones(len(y),bool))]:
                sel=mask&ok;z=w[sel];truth=y[sel];met=U.metric(y[mask],w[mask])
                vals={'loss_'+c:float(-np.log(z[truth==j,j].clip(1e-12)).mean()) for j,c in enumerate(cls)}
                recalls={'recall_'+c:sum(mask&(y==j)&(w[:,3]==j))/sum(mask&(y==j)) for j,c in enumerate(cls)}
                for j,c in enumerate(cls[:2]):
                    m=(truth==j)|(truth==2);target=truth[m]==2;pair=z[m,2]/(z[m,j]+z[m,2]).clip(1e-12)
                    vals['auc_vs_'+c]=auc(target,pair);vals['low_vs_'+c]=low(target,pair)
                rows.append(dict(key=key,cut_rule=rule,group=cohort,closures=close if key!='actual' else 1,**met,**vals,**recalls))
        np.savez_compressed(P/(rule+'_oof.npz'),ids=h.index.to_numpy(str),**data)
    tab=save(rows,'metrics')
    prior=pd.read_csv(ROOT/'v101_102e/results/repair_metrics.csv')
    for g in ['sparse','combined']:
        w=tab.query("group==@g and cut_rule=='sparse' and key=='actual'").iloc[0]
        ref0=prior.query("group==@g and arm=='frozen'").iloc[0]
        for name in ['recall','AP','FPR','precision_083','loss','balanced','low','macro_F1','gates','TP','FP']:
            assert np.isclose(w[name],ref0[name])
    bits=trial_names();v=tab[tab.key.isin(bits)]
    terms=['class_channels','repeat_change','phase','uncertainty','balance','temperature']
    effects=[]
    for (rule,g),a in v.groupby(['cut_rule','group']):
        table=a.set_index('key').loc[bits]
        sign=2*np.array([list(map(int,b[1:])) for b in bits])-1
        for depth in range(1,7):
            for idx in itertools.combinations(range(6),depth):
                # Orthogonal contrasts. For interactions of order m report the full difference of differences.
                s=np.prod(sign[:,idx],axis=1)
                values={}
                for name in ['AP','low','macro_F1','loss','balanced','ECE','FPR','recall','closures','loss_Ibc','recall_II','auc_vs_Ia','auc_vs_II']:
                    values[name]=(table.loc[s==1,name].mean()-table.loc[s==-1,name].mean())*2**(depth-1)
                effects.append(dict(rule=rule,group=g,order=depth,term=' x '.join(terms[i] for i in idx),**values))
    e=save(effects,'factorial')
    keys=['actual','recut',MAIN,'self1111','g111011','g101111','g011111','random1','uniform1','k41','k161','flatET0','tree_aware11','retain_Ia_et','retain_Ia_net','mean_net']
    print(tab.query("cut_rule=='sparse' and group=='sparse' and key in @keys")[['key','AP','low','TP','FP','macro_F1','balanced','loss','closures','gates']].round(4).to_string(index=False))
    print(e.query("rule=='sparse' and group=='sparse' and order==1").round(4).to_string(index=False))
    print('Pass',tab.passes.sum(),'of',len(tab))
if __name__=='__main__':score()
