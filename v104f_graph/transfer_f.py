"""Restricted historical refits. Keep every original role disjoint and remove target domain from all fitting."""
from graph_f import *
from sklearn.metrics import log_loss,f1_score
def run():
    h,Y,sp,ref,x,s,pts=source();y=Y[sp];ok=s.usable.to_numpy();z,u=channels(x,pts)
    part=h[sp];src=part.source.to_numpy()
    field=pd.read_csv(ROOT/'v101s/results/parents.csv',index_col=0).reindex(part.index).field
    ev=pd.read_csv(C/'timed_events.csv')
    t=ev[ev['index']==0].set_index('object_id').reindex(part.index)
    field=field.fillna(t.field_irsa).fillna(t.field_fink).to_numpy()
    east=part.ra.to_numpy()<180
    early=part.trigger.to_numpy()<59580
    record=part.classification_receipt_mjd.fillna(part.spec_record).to_numpy()
    closed=((part.trigger.to_numpy()+90)<59580)&(record<59580)
    sides={'to_ALeRCE':(src=='BTSbot',src=='ALeRCE'),'to_BTSbot':(src=='ALeRCE',src=='BTSbot'),
       'pre2022_to_later':(closed,~early),'RA_west_to_east':(~east,east),'RA_east_to_west':(east,~east),
       'to_field_mod4_0':(np.isfinite(field)&(field%4!=0),np.isfinite(field)&(field%4==0))}
    ledger=[];rows=[];allout={}
    for task,(fit,test) in sides.items():
        assert not (fit&test).any()
        out={};seen=[];mintr=1e6
        for k in range(5):
            tr,ca,th,te=local_roles(h,sp,ok,k)
            tr,ca,th=(j[fit[j]] for j in [tr,ca,th]);te=te[test[te]]
            if not len(te):continue
            seen.extend(te)
            mintr=min(mintr,sum(y[tr]==2))
            ledger.append(dict(task=task,fold=k,**{f'{key}_{suffix}':len(j) if suffix=='n' else sum(y[j]==2) for key,j in [('train',tr),('cal',ca),('cut',th),('test',te)] for suffix in ['n','Ibc']}))
            if len(np.unique(y[tr]))<3:continue
            for tag,aware,control in [('no_graph',1,'none'),('plain',0,'real'),('full',1,'real')]:
                a,_=inputs(z,u,x,tr,1,1,aware,1,control=control,salt=k)
                for wt in ([1,0] if tag=='full' else [1]):
                    raw,_=ensemble(a,y,tr,wt,k)
                    for temp in ([1,0] if tag=='full' and wt else [1]):
                        key=tag if wt and temp else ('no_balance' if not wt else 'no_temperature')
                        p=temperature(raw,y,ca)[0] if temp and len(ca) and len(np.unique(y[ca]))==3 else raw
                        b=cutoff(y[th],p[th,2]) if 0<sum(y[th]==2)<len(th) else np.nextafter(1.,2.)
                        if key not in out:
                            out[key]=np.full((len(y),4),np.nan);out[key][:,3]=-1
                        out[key][te]=decide(p[te],b)
        assert sorted(seen)==list(np.flatnonzero(ok&test))
        for key,v in out.items():
            good=v[:,3]>=0
            assert (test|~good).all()
            pp=v[good,:3];target=y[good]==2
            rows.append(dict(task=task,method=key,min_train_Ibc=mintr,enrolled=sum(test),scored=sum(good),Ibc=sum(test&(y==2)),scored_Ibc=sum(target),
              AP=ap(target,pp[:,2]),low=low(target,pp[:,2]),loss=log_loss(y[good],pp,labels=[0,1,2]),
              balanced=np.mean([-np.log(pp[y[good]==j,j].clip(1e-12)).mean() for j in range(3)]),
              macro_F1=f1_score(y[test],v[test,3],labels=[0,1,2],average='macro'),TP=sum((y==2)&(v[:,3]==2)),FP=sum((y!=2)&(v[:,3]==2))))
            allout[task+'_'+key]=v
        print('Restricted refit',task,mintr,flush=True)
    save(ledger,'transfer_roles')
    tab=save(rows,'transfer');print(tab.pivot(index='task',columns='method',values='AP').round(4))
    np.savez_compressed(P/'transfer.npz',ids=part.index.to_numpy(str),**allout)
if __name__=='__main__':run()
