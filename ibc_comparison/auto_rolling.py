"""Train detection-only rival experts at each January cutoff, before opening 2024 outcomes."""
from auto_data import OUT,HERE,np,pd,joblib
from extend_model import objects,Experts
from threadpoolctl import threadpool_limits
from precision_metrics import decision,baseline
from sklearn.metrics import roc_auc_score

def stricter(v):
    return dict(ia=v.Ia>0,ii=v.IIb>np.log(3),
                ia_agree=(v.Ia_linear>0)&(v.Ia_trees>0),
                iib_agree=(v.IIb_linear>0)&(v.IIb_trees>0))
def trial():
    p,tr,t=objects()
    d=baseline()
    assert not set(t.index)&set(tr.index)
    plain=pd.read_parquet(HERE/'extended/physical_base_plain.parquet')
    # Prior years only, full 90 days elapsed. Recompute the class proportions every fold.
    rows=[]
    blocks=[]
    for y in range(2021,2025):
        cutoff=(pd.Timestamp(y,1,1)-pd.Timestamp('1858-11-17')).days
        previous=p.loc[p.start+90<cutoff]
        assert previous.index.is_unique and (previous.start+90).max()<cutoff
        counts=previous.species.value_counts()
        print('Cutoff',y,len(previous),counts.to_dict(),flush=True)
        test=t.loc[t.year.eq(y)]
        expert=Experts('no_flux').fit([plain],previous)
        joblib.dump(expert,OUT/f'rival_{y}.joblib',compress=1)
        if y==2024:break
        assert not set(previous.index)&set(test.index) and test.start.min()>=cutoff
        pred=expert.predict(plain.loc[test.index])
        blocks.append(pred)
        for tag in ['Ia','IIb']:
            m=test.species.isin([tag,'Ibc'])
            rows.append(dict(year=y,competitor=tag,n_train=len(previous),n_type=int(counts[tag]),
              n_Ibc=int(counts['Ibc']),n_eval=int(m.sum()),auc=roc_auc_score(test.species[m].eq(tag),pred.loc[m,tag])))
    v=pd.concat(blocks).loc[d.index]
    v.to_parquet(OUT/'rival_scores.parquet')
    pd.DataFrame(rows).to_csv(OUT/'rival_training.csv',index=False)
    k=pd.read_csv(OUT/'development_base.csv',index_col='parent').loc[d.index].automatic
    compare=[]
    veto=stricter(v)
    for name,q in list(veto.items()):
        for tag in ['ia','iib']:
            key='Ia' if tag=='ia' else 'IIb'
            if not name.startswith(tag): continue
            for n in [2.,3.,5.,10.]:
                veto[f'{name}_{n}']=q&(v[key]>np.log(n))
    for name,q in veto.items():
        compare.append(dict(check=name,**decision(d,k&~q)))
    cmp=pd.DataFrame(compare)
    cmp.to_csv(OUT/'rival_ablation.csv',index=False)
    print(cmp[['check','tp','fp','retained','Ia','IIb','II_other']].to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):trial()

