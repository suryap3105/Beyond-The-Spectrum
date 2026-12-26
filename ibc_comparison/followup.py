"""Inspect replication by seed, horizon and year. No tests against a freshly chosen best row."""
from uncertainty import paired,OUT,OA,pd,np,threadpool_limits
from common import stats,SEEDS

def main():
    robust=pd.read_csv(OUT/'robust.csv.gz',float_precision='round_trip')
    old=pd.read_csv(OA/'results/predictions.csv').query('survey==origin').set_index('parent')
    conflict=pd.read_csv(OA/'results/evidence.csv',index_col='parent').cross_boundary
    rows=[]
    ci=[]
    budgets=[]
    for survey in ['ATLAS','ZTF']:
        v=pd.read_csv(OUT/(survey+'_scores.csv.gz'),float_precision='round_trip').query('survey==origin')
        base=v[v.view=='base'].set_index('parent')
        d=robust[(robust.survey==survey)&(robust.split=='later')]
        for day in [30,60,90,'mean']:
            view={30:'d30',60:'d60',90:'base','mean':'base'}[day]
            frame=v[v.view==view].set_index('parent')[['OANet','year','y','n','family','label','z']].copy()
            if day=='mean':
                group=d.groupby('parent').mean(numeric_only=True)
            else:
                group=d[d.window==day].set_index('parent')
            assert frame.index.is_unique and set(group.index)==set(frame.index)
            arms=['phys_blend','z_blend','z_pair']
            for arm in arms:
                frame[arm]=group[arm]
            frame['fallback']=frame.z_blend.where(frame.z.notna(),frame.phys_blend)
            frame['OANet_90']=base.OANet
            for arm in ['OANet','OANet_90']+arms+['fallback']:
                rk=frame.groupby('year')[arm].rank(method='max',ascending=False)
                orig=frame.groupby('year').OANet_90.rank(method='max',ascending=False)
                for n in [5,10,20,30,50,100]:
                    budgets.append(dict(survey=survey,window=day,arm=arm,k=n,hits=int(frame.y@(rk<=n)),
                                        used=(rk<=n).sum()))
                hit=(rk<=10)&(frame.y==1)
                oldhit=(orig<=10)&(frame.y==1)
                stable=np.nan
                if arm in arms:
                    ranks=pd.concat([group.groupby('year')[arm+'_'+str(i)].rank(ascending=False,method='max') for i in SEEDS],axis=1)
                    stable=((ranks<=10).all(axis=1)&hit).sum()
                if arm=='OANet_90':
                    x=old.loc[frame.index]
                    ranks=x.groupby('year')[['OANet_'+str(i) for i in SEEDS]].rank(ascending=False,method='max')
                    stable=((ranks<=10).all(axis=1)&hit).sum()
                flags={'all':frame.y>=0,'no_conflict':~conflict.loc[frame.index],
                       'sparse':frame.n<14,'has_z':frame.z.notna(),'missing_z':frame.z.isna()}
                flags.update({str(year):frame.year==year for year in frame.year.unique()})
                for sub,mask in flags.items():
                    g=frame[mask]
                    if g.y.nunique()<2:
                        continue
                    rows.append(dict(survey=survey,window=day,arm=arm,sub=sub,
                         full_hits=(hit&mask).sum(),FP_II=((rk<=10)&mask&frame.family.eq('II')).sum(),
                         FP_Ia=((rk<=10)&mask&frame.family.eq('Ia')).sum(),
                         added=(hit&~oldhit&mask).sum(),lost=(oldhit&~hit&mask).sum(),
                         stable_hits=stable if sub=='all' else np.nan,**stats(g.y,g.year,g[arm])))
            if day in (30,90,'mean'):
                ci+=paired(frame,frame.year.values,survey+'_'+str(day),'OANet_90',arms+['fallback'])
            if day==30:
                ci+=paired(frame,frame.year.values,survey+'_30','OANet',arms+['fallback'])
    pd.DataFrame(rows).to_csv(OUT/'replication.csv',index=False)
    pd.DataFrame(ci).to_csv(OUT/'replication_intervals.csv',index=False)
    pd.DataFrame(budgets).to_csv(OUT/'budgets.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
