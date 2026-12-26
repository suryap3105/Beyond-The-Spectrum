"""Reproduce the original comparisons and fit matched training and photometry interventions."""
from features_a import *
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
F=R/'forecasts'
ARMS={'baseline':(0,'none'),'training':(0,'sparse'),'information':(2,'none'),'both':(2,'sparse')}
EXTRA={'detections':(1,'none'),'both_det':(1,'sparse'),'all_quality':(2,'all')}
def init():
    global h,a,y,data,ids
    check('transfer')
    h=old_data();a=new_data().join(df(R/'fields.csv'))
    assert a.training_allowed.notna().all()
    y=pd.concat([h.truth,a.truth]).map(B.codes).to_numpy(int)
    data=U.read(R/'features.npz');ids=data['ids']
    assert np.array_equal(ids,np.r_[h.index.to_numpy(str),a.index.to_numpy(str)])
    assert not a.loc[a.training_allowed,'master_match'].any()
    K.init()
    assert np.array_equal(K.y,y[:N]) and np.array_equal(K.ids[:N],ids[:N])
def supplement(k,kind):
    if kind=='none':return np.array([],int)
    j=a.training_allowed.copy()
    if kind=='sparse':j&=~a.quality
    if k==30:j&=(a.year<=2020)&(a.created<59215)&(a.trigger+90<59215)
    if 31<=k<37:
        offset=0 if k==31 else k-32
        j&=a.field.notna()&(((a.field-offset)%5)>=2)
    if k>=37:j&=(((np.floor(a.ra/72)-(k-37))%5)>=2)
    return N+np.flatnonzero(j.to_numpy())
def learn(tr,x,z,seed):
    w=1/np.sqrt(np.bincount(y[tr])[y[tr]]);w/=w.mean()
    f=U.T.fitmodel('lgb',x,y,tr,w,seed,False)[0]
    j=y[tr]!=1
    def pair(features):
        model=U.T.A.model('lgb',seed+1)
        model.fit(features[tr[j]],(y[tr[j]]==2).astype(int),sample_weight=w[j]/w[j].mean())
        return model
    return dict(flat=f,cond=pair(x),peak_pair=pair(z))
def score(raw,s):
    nc=len(s['cal']);nt=len(s['cut']);b=Y.raw3(raw)
    cf=U.T.fitcal(b[:nc],y[s['cal']],np.ones(nc,bool),0,2)
    pv=U.T.predict(b,0,2,cf)
    rule=Z.operating(y[s['cut']],pv[nc:nc+nt,2]);cut=rule['cut']
    assert Z.feasible(y[s['cut']],pv[nc:nc+nt,2]>=cut)
    return Y.decide(pv[nc+nt:],cut),cf,rule
def fresh():
    x=U.read(R/'fresh.npz')
    assert np.array_equal(x.pop('ids'),a.index)
    fold=x.pop('fold');rows=[]
    for key,v in x.items():
        for g,j in [('eligible',a.training_allowed),('sparse',a.training_allowed&~a.quality)]:
            for k,arr in enumerate([*v,v[fold,np.arange(len(a))]]):
                m=U.metric(y[N:][j],arr[j])
                rows.append(dict(key=key,group=g,rep='assigned' if k==5 else str(k),**m))
    outputs(rows,'independent_transfer')
    print('Retained',a.loc[a.training_allowed].groupby(['quality','truth']).size().to_dict(),flush=True)
def one(k):
    stamp=B.sha(R/'fit_seal.json')
    dest=F/f'v{k:02}.npz'
    if dest.exists():
        with np.load(dest) as b:assert b['stamp'].item()==stamp
        return
    s=K.roles(k);t=s['train'];ix=s['test'];order=np.r_[s['cal'],s['cut'],ix]
    controls=joblib.load(U.M/f'fit{k:02}.joblib')['models'][0]
    with np.load(U.F/f'fold{k:02}.npz') as b:
        assert np.array_equal(ix,b['ix'])
        old=dict(zip(b['keys'],b['values']))
    result={};raw={};train={};log=[];params={}
    arms={**ARMS,**(EXTRA if k<5 else {})}
    for arm,(level,kind) in arms.items():
        inc=supplement(k,kind)
        tr=np.r_[t,inc]
        K.splitcheck([tr,s['cal'],s['cut'],ix])
        assert len(set(inc))==len(inc) and not set(ids[inc])&set(ids[:N])
        x=data['x'][level];z=data['z'][level]
        model=controls if arm=='baseline' else learn(tr,x,z,K.seed(k))
        train['tr_'+arm]=tr
        if k<5 and arm in ('training','information','both'):
            joblib.dump(model,F/f'model{k:02}_{arm}.joblib',compress=1)
        views=[(arm,x,z)]
        if arm=='baseline' and k<5:
            for lev,name in [(1,'fixed_det'),(2,'fixed_full')]:
                views.append((name,data['x'][lev],data['z'][lev]))
        for label,xx,zz in views:
            v=G.heads(model,xx[order],zz[order],False)
            for policy,q in v.items():
                key=policy+'__'+label;raw[key]=q
                if label.startswith('fixed_'):
                    c,u=params[policy+'__baseline'][:2],params[policy+'__baseline'][2]
                    p=U.T.predict(Y.raw3(q[-len(ix):]),0,2,c)
                    result[key]=Y.decide(p,u);params[key]=np.r_[c,u]
                    continue
                arr,cf,rule=score(q,s);params[key]=np.r_[cf,rule['cut']]
                if label=='baseline':np.testing.assert_allclose(arr,old[policy],rtol=0,atol=1.e-9)
                result[key]=arr
                log.append(dict(rep=k,key=key,inc=len(inc),inc_Ibc=sum(y[inc]==2),**rule))
    pd.DataFrame(log).to_csv(F/f'v{k:02}.csv',index=False)
    U.write(dest,keys=list(result),ix=ix,cal=s['cal'],cut=s['cut'],**train,values=np.stack(list(result.values())),
         params=np.stack(list(params.values())),raw=np.stack(list(raw.values())),stamp=stamp)
    if k<5 or k%5==4:print('Finished',k,len(ix),len(result),flush=True)
def run():
    F.mkdir(exist_ok=True)
    init()
    lock('fit',[R/'transfer_seal.json',P/'fit_a.py',P/'field_a.py',R/'fields.csv',*S.glob('field*'),B.V/'inputs/identity_records.csv.gz'])
    fresh()
    with ThreadPoolExecutor(2) as w:list(w.map(one,[*range(5),*range(30,42),*range(5,30)]))
    lock('forecast',[R/'fit_seal.json',R/'independent_transfer.csv',*F.glob('*')])
if __name__=='__main__':run()
