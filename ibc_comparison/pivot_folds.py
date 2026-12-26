"""Compare to released predictions on identical parents and the published fold assignments."""
from pivot_model import *
from phase import load,ROOT,OUT
from controls import correct
from common import stats
from joblib import Parallel,delayed
from sklearn.metrics import f1_score


def fold(z,k,tr,te,x,aux):
    assert not tr.index.intersection(te.index).size and not tr.parent.isin(te.parent).any()
    assert tr.Fold.ne(k).all() and te.Fold.eq(k).all()
    with threadpool_limits(limits=1):
        s=te[['y','year','truth','subtype','n','Fold','parent']].copy()
        for tag,data in [('physical',x),('fusion',pd.concat([x,aux],axis=1))]:
            # One fixed seed for each outside-fold fit.
            trf=x.loc[tr.index]
            tef=x.loc[te.index]
            models=[None,None]
            if z and tef.known_salt_z.notna().all():
                models[1]=train([data.loc[tr.index]],tr,True,(19,))
                pred=models[1].predict(data.loc[te.index])
            else:
                models[0]=train([data.loc[tr.index]],tr,False,(19,))
                if z:
                    models[1]=train([data.loc[tr.index]],tr,True,(19,))
                    pred=route(models,data.loc[te.index])
                else:
                    pred=models[0].predict(data.loc[te.index])
            for arm,p in pred.items():
                name=tag+'_'+arm
                s[name]=p[:,2]
                s[name+'_class']=p.argmax(1)
                if arm=='blend':
                    s[name+'_Ia']=p[:,0]
                    s[name+'_II']=p[:,1]
    print(z,k,len(tr),len(s),flush=True)
    return s


def run():
    d,bank=load()
    d['label']=d.subtype
    d['family']=d.truth
    x=pd.read_parquet(CACHE/'phase.parquet').loc[d.index]
    aux=pd.DataFrame(np.column_stack([bank['gr'],bank['post']])[d.row],index=d.index).add_prefix('aux_')
    rows=[]
    roles=pd.read_csv(ROOT/'inputs/roles.csv.gz')
    with Parallel(n_jobs=3) as pool:
        for panel,z in [('folds_noz',False),('folds_z',True),('chronological',True)]:
            old=pd.read_csv(OUT/(panel+'.csv'),index_col='oid',float_precision='round_trip')
            jobs=[]
            if panel=='chronological':
                for k in range(4,8):
                    r=roles[roles.fold==k]
                    a=r.loc[r.role=='train','object_id']
                    b=r.loc[r.role=='test','object_id']
                    tr=d.loc[d.index.intersection(a)].assign(Fold=-1)
                    te=d.loc[b].assign(Fold=k)
                    assert tr.available_mjd.max()<=te.available_mjd.min()
                    jobs.append(delayed(fold)(z,k,tr,te,x,aux))
            else:
                sp=correct(z)
                q=d.join(sp[['Fold','Label']],how='inner')
                assert q.y.eq(q.Label.eq(4)).all()
                for k in range(10):
                    jobs.append(delayed(fold)(z,k,q[q.Fold!=k],q[q.Fold==k],x,aux))
            s=pd.concat(pool(jobs)).loc[old.index]
            assert s.index.is_unique and s.parent.is_unique and (s.Fold==old.Fold).all() and (s.y==old.y).all()
            s=s.join(old[old.columns.difference(s.columns)])
            if panel!='chronological':
                s['prior_corrected']=sp.prior_corrected
            s.to_csv(CACHE/(panel+'.csv'),index_label='oid')
            for arm in [v[:-6] for v in s if v.endswith('_class')]+(['prior_corrected'] if 'prior_corrected' in s else []):
                r=stats(s.y,s.year,s[arm])
                top=s[arm].rank(method='max',ascending=False)<=30
                ii=s.subtype.eq('SN IIb')
                sparse=s.n.lt(14)
                dec=s.get(arm+'_class')
                ext={}
                if dec is not None:
                    pos=dec.eq(2)
                    ext=dict(callTP=int(pos@s.y),callFP=int(pos@(1-s.y)),macro3=f1_score(s.truth.map(CL.index),dec,average='macro'),
                             callF1=f1_score(s.y,pos),callIIb=int((ii&pos).sum()))
                rows.append(dict(panel=panel,arm=arm,**r,top30=int(top@s.y),sparse30=int((top&sparse)@s.y),
                                 iib30=int((top&ii).sum()),**ext))
            df=pd.DataFrame(rows)
            df.to_csv(CACHE/'phase_metrics.csv',index=False)
            print(df[df.panel==panel][['panel','arm','AP','Brier','R02','top30','sparse30','iib30','callF1']].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    run()
