"""One-versus-Ibc peculiar-Ia experts. All fitting uses pre-2024 observations."""
from rare import HERE,ROOT,np,pd,json,PEC,features,fit,predict,StratifiedKFold,threadpool_limits,joblib
from guard import protect,risks,calibrate
import warnings
TYPES={'Iax':['SN Iax'],'bg':['SN Ia-91bg'],'other_pec':['SN Ia-pec','SN Ia-CSM','SN Ia-SC']}
def train():
    p=pd.read_csv(ROOT/'extended/objects.csv',index_col='parent')
    a=pd.read_csv(HERE/'rare_training.csv',index_col='parent')
    tr=pd.concat([p,a],axis=0)
    allx=features(pd.concat([pd.read_parquet(ROOT/'extended/physical_base_plain.parquet'),
        pd.read_parquet(HERE/'rare_training.parquet'),pd.read_parquet(ROOT/'automatic/fit_fixed.parquet')]))
    assert allx.index.is_unique and tr.index.is_unique
    results=[]
    for year in range(2021,2025):
        cutoff=(pd.Timestamp(year,1,1)-pd.Timestamp('1858-11-17')).days
        t=tr[tr.start+90<cutoff]
        idx=p.index[p.year.eq(year)&p.status.eq('later')] if year!=2024 else pd.read_parquet(ROOT/'automatic/info.parquet').index
        assert not set(idx)&set(t.index)
        o=pd.DataFrame(index=idx)
        for tag,kind in TYPES.items():
            eligible=t[t.family.eq('Ibc')|t.label.isin(kind)]
            y=eligible.label.isin(kind).astype(int).to_numpy()
            x=allx.loc[eligible.index].to_numpy()
            scores=np.empty((len(y),2))
            for l,r in StratifiedKFold(min(5,int(y.sum())),shuffle=True,random_state=329).split(x,y):
                scores[r]=predict(fit(x[l],y[l]),x[r])
            trained=fit(x,y)
            val=predict(trained,allx.loc[idx].to_numpy())
            caps=scores[y==0].max(axis=0)
            o[tag]=val[:,0]
            o[tag+'_floor']=val[:,1]
            o[tag+'_alert']=val[:,0]>caps[0]
            o[tag+'_cap0']=caps[0]
            print(year,tag,int(y.sum()),caps,flush=True)
            if year==2024:joblib.dump((trained,list(allx.columns),caps),HERE/(tag+'.joblib'),compress=1)
        results.append(o)
    sub=pd.concat(results)
    s=pd.read_csv(HERE/'specialists.csv',index_col=0).join(sub)
    assert s.notna().all().all()
    s.to_csv(HERE/'risk_scores.csv')
    d=pd.read_csv(ROOT/'automatic/development_base.csv',index_col='parent')
    panel=pd.read_csv(ROOT/'early/results.csv',index_col='parent').loc[d.index]
    old=pd.read_csv(ROOT/'early/replay_base.csv',index_col='parent').loc[d.index]
    for k in ['automatic_panel','automatic_panel_recovery']:assert panel[k].equals(old[k])
    q=protect(d,panel)
    r=pd.read_parquet(ROOT/'automatic/rival_scores.parquet').loc[d.index]
    limits=calibrate(q,risks(r,s.loc[d.index]),d.family.eq('Ibc'))
    (HERE/'calibration.json').write_text(json.dumps(limits,indent=2))

def infer(frame):
    x=features(frame)
    result=pd.DataFrame(index=x.index)
    for tag in ['pec','IIb',*TYPES]:
        trained,cols,caps=joblib.load(HERE/(tag+'.joblib'))
        val=predict(trained,x.loc[:,cols].to_numpy())
        result[tag]=val[:,0]
        result[tag+'_floor']=val[:,1]
        result[tag+'_alert']=val[:,0]>caps[0]
        result[tag+'_cap0']=caps[0]
    return result

if __name__=='__main__':
    warnings.filterwarnings('ignore',message='X does not have valid feature names')
    with threadpool_limits(limits=1):train()

