from ab import *
import joblib
def main():
    a,h=before('a_input.py')
    inputs=read(pinned(T/'E/plan/inputs.json',h['inputs']))
    source=read(pinned(R/'sources.json',inputs['sources.json']))
    train=pd.read_csv(pinned(T/'E/fit/free_training.csv','2619912a6861be55bf6f41d1ed5aed46e7d63f00a2647c1714892213517b22ac'))
    a['actual_train']=a.manifest_row.isin(train.manifest_row)
    assert a[a.actual_train].manifest_row.tolist()==train.manifest_row.tolist() and len(train)==893
    m=pd.read_parquet(pinned(R/'parents.parquet',inputs['parents.parquet']),columns=['parent','zp','ext0','ext1'],filters=[('parent','in',a.parent.tolist())]).loc[a.parent]
    core=a.source.eq('core')
    cutoff=60310
    assert todate(cutoff)==pd.Timestamp('2024-01-01')
    name='oanet_0.8/data/processed/development.parquet'
    cols=['parent','mjd','band','flux','sigma']
    raw=pd.read_parquet(pinned(BASE/name,inputs[name]),columns=cols,filters=[('parent','in',a.loc[core,'parent'].tolist()),('mjd','<',cutoff)])
    t=raw.parent.map(a.set_index('parent').start)
    raw=raw[(raw.flux>=5*raw.sigma)&(raw.mjd>=t-1e-8)&(raw.mjd<=t+90)]
    v={p:x[cols[1:]].sort_values('mjd',kind='stable').to_numpy(float) for p,x in raw.groupby('parent')}
    early='ibc_comparison/early/detections.joblib'
    atlas=joblib.load(pinned(BASE/early,source[early]))
    ext='ibc_comparison/extended/visits.joblib'
    other=joblib.load(pinned(BASE/ext,source[ext]))
    arrays=[]
    checks=[]
    for r in a.itertuples():
        p=r.parent
        if r.survey=='ATLAS':arr=atlas[p][:,:4].copy()
        elif r.source=='supplemental peculiar':
            key='ibc_comparison/direct/rest/'+r.oid+'.json'
            d=pd.DataFrame(read(pinned(BASE/key,source[key])))
            d=d[d.fid.isin([1,2])&d.magpsf.between(10,24)&d.sigmapsf.between(.001,.22)&d.isdiffpos.astype(str).str.lower().isin(['1','1.0','t','true'])&d.rb.ge(.5)&~d.dubious.fillna(False).astype(bool)]
            f=10**(.4*(27.5-d.magpsf))
            b=np.c_[d.mjd,d.fid-1,f,.4*np.log(10)*f*d.sigmapsf]
            b=b[np.lexsort((b[:,3],b[:,0],b[:,1]))]
            b=b[np.r_[True,(np.diff(b[:,1])!=0)|(np.diff(b[:,0])>2/86400)]]
            b=b[(b[:,2]>=5*b[:,3])&(b[:,0]<=r.start+90)]
            arr=b[np.argsort(b[:,0],kind='stable')]
        elif r.source=='core':arr=v[p]
        else:
            assert r.stage=='development' and r.source in ['BTS additional','ZTF additional','ZTF extra']
            arr=other[p][:,:4].copy()
        tm,b,f,e=arr.T
        assert len(tm)==r.visits and abs(tm.min()-r.start)<1e-4 and tm.max()<cutoff and tm.max()-r.start<90.0001,(r.idx,len(tm),r.visits)
        assert np.isin(b,[0,1]).all() and min(e)>0 and np.isfinite(arr).all()
        info=m.loc[p]
        scale=10.**(.4*(23.90006562228-info.zp+np.where(b==0,info.ext0,info.ext1)))
        f=f*scale
        e=e*scale
        assert abs(23.9000656-2.5*np.log10(max(f))-r.apparent_peak)<1e-5,(r.idx,r.survey)
        ref=(b==1) if (b==1).any() else (b==0)
        j=np.argmax(np.where(ref,f,-np.inf))
        x=np.c_[np.full(len(tm),r.idx),tm-tm[j],b,f/f[j],e/f[j]]
        arrays.append(x)
        counts=[]; var=[]
        for band in [0,1]:
            k=b==band
            counts.append(sum(k&(f>=3*e)))
            var.append(bool(k.any() and np.ptp(f[k])>=3*e[k].mean() and f[k].std()>=e[k].mean()))
        checks.append([r.idx,*counts,min(counts)>=5,all(var)])
    out=D/'a_input'
    out.mkdir()
    data=pd.DataFrame(np.concatenate(arrays),columns=['idx','t','band','flux','sigma']).astype({'idx':'int32','band':'int32'})
    data.to_parquet(out/'lightcurves.parquet',index=False)
    a[['idx','parent','stage','year','survey','manifest_row','actual_train','sparse','calendar_capped','visits']].to_csv(out/'roster.csv',index=False,lineterminator='\n')
    write(out/'cuts.csv',pd.DataFrame(checks,columns=['idx','blue','red','count_pass','variability_pass']))
    finish(out,frame=len(a),train=len(train),points=len(data),max_n=int(a.visits.max()),peaks_verified=len(checks))
    print(len(a),len(train),len(data),a.visits.max())
if __name__=='__main__':main()
