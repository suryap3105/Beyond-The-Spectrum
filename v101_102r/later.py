"""Only join the previously inspected 2025/26 archive after the new predictions are sealed."""
from research import *
from score import groups as retrospective
def main():
    C.verify(R/'plan.json');C.verify(R/'forecast_seal.json')
    full,_,t,ix=B.dataset()
    assert (t[ix]<0).all()
    with np.load(M/'unlabelled.npz',allow_pickle=False) as blob:
        assert np.array_equal(blob['ids'],full.index[ix])
        forecasts={k:blob[k] for k in blob.files if k!='ids'}
    full,y=B.join_labels(full,t,ix);y0=y[ix]
    groups=retrospective(full,y,ix)
    groups['sparse']=groups['usable']&~full.Q_D.values[ix]
    groups['unknown_z']=groups['usable']&~full.redshift.gt(0).values[ix]
    p,d=B.get_controls(full,ix)['F0']
    scores={'F0':np.column_stack([p,d])}
    with np.load(C.R/'predictions.npz') as previous:
        assert np.array_equal(previous['later'],full.index[ix])
        scores['V102']=np.column_stack([previous['lgb__full__prob'],previous['lgb__full__decision']])
    scores.update(forecasts)
    for key,output in list(scores.items()):
        if key!='F0':scores["F0_then_"+key]=np.where((d>=0)[:,None],scores['F0'],output)
    rows=[];subs=[];common=[]
    for key,out in scores.items():
        for group in ['enrolled','matched','extra','sparse','unknown_z','usable','usable_2025','usable_2026','extra_2025','extra_2026']:
            g=groups[group]
            assert (y0[g]>=0).all()
            if not (out[g,3]>=0).any():continue
            rows.append(dict(key=key,group=group,**metric(y0[g],out[g])))
            if group not in ['enrolled','extra','matched']:continue
            for label in np.unique(full.subtype.values[ix][g]):
                m=g&(full.subtype.values[ix]==label)
                subs.append(dict(key=key,group=group,label=label,n=sum(m),Ibc=sum(y0[m]==2),as_Ia=sum(out[m,3]==0),
                                 as_II=sum(out[m,3]==1),as_Ibc=sum(out[m,3]==2),abstained=sum(out[m,3]<0)))
            for ref in ['F0','V102',tag('dated',0)]:
                m=g&(out[:,3]>=0)&(scores[ref][:,3]>=0)
                if not m.any():continue
                a=metric(y0[m],out[m]);b=metric(y0[m],scores[ref][m])
                common.append(dict(reference=ref,key=key,group=group,n=sum(m),Ibc=sum(y0[m]==2),
                    **{field:a[field]-b[field] for field in ["AP","low","TP","FP","recall","loss","balanced"]}))
    df=pd.DataFrame(rows)
    df.to_csv(R/'later.csv',index=False)
    pd.DataFrame(subs).to_csv(R/'subtypes.csv',index=False)
    pd.DataFrame(common).to_csv(R/'common_support.csv',index=False)
    print(df.query("group=='enrolled'")[['key','enrolled','Ibc','TP','FP','recall','precision_083','AP','low','gates']].round(4).to_string(index=False),flush=True)
if __name__=="__main__":main()
