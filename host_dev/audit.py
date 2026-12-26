"""Class linkage and descriptive diagnostic summaries following the association seal."""
from base import *
import math
from scipy.stats import norm
from itertools import product
LOCK='4d82ed54d1b8b3d5ffe5587d8fb2f9023395e93b'
CLASSES=['Ibc','IIb','peculiar_Ia','other_Ia','other_II']
FLAGS=['field_supported','SDSS_DR14_prior','TwoMRS_prior','SDSS_DR14_overlap','TwoMRS_overlap','contamination',
       'associated','ambiguous','apparent_hostless','unknown_coverage','unresolved_size','sdss_host','twomrs_host',
       'photo_reported','photo_usable','spec_reported','spec_usable','conflicting_spec','dist_available','photo_only',
       'color_available','luminosity_available','sparse','calendar_capped','east_associated','west_associated']
COMPARE=['field_supported','associated','photo_usable','spec_usable','dist_available','color_available','luminosity_available']
def label(v):
    if v in ('SN Ib','SN Ic','SN Ic-BL','SN Ib/c'):return 'Ibc'
    if v=='SN IIb':return 'IIb'
    if v.startswith('SN Ia') and v!='SN Ia' and '91T' not in v:return 'peculiar_Ia'
    if v.startswith('SN Ia'):return 'other_Ia'
    if v.startswith('SN II'):return 'other_II'
    raise ValueError('Unknown class')
def labels(a,config):
    for name in ['event_audit.csv','associations.parquet','receipt.json']:tracked(D/'prelabel'/name,LOCK)
    inputs=read(pinned(T/'E/plan/inputs.json',config['archive']['inputs']))
    q=a.set_index('parent')
    chunks=[]
    for role in ['fit','inner','refit_only']:
        subset=q[q.role.eq(role)]
        assert subset.stage.eq('development').all()
        name=role+'_truth.csv'
        ids={k.encode() for k in subset.index}
        with pinned(R/name,inputs[name]).open('rb') as f:
            b=io.BytesIO(f.readline()+b''.join(r for r in f if r.split(b',',1)[0] in ids))
        z=pd.read_csv(b,index_col='parent').label
        assert z.index.is_unique and set(z.index)==set(subset.index)
        chunks.append(z)
    v=pd.read_parquet(pinned(T/'E/results/evaluation_labels.parquet',config['archive']['eval_labels']),
                      columns=['parent','manifest_row','year','label'])
    if 'parent' in v:v=v.set_index('parent')
    ev=q[q.role.eq('outer')]
    assert set(v.index)==set(ev.index) and v.index.is_unique and v.year.between(2021,2023).all()
    assert v.loc[ev.index].manifest_row.eq(ev.manifest_row).all()
    chunks.append(v.label)
    classes=pd.concat(chunks).map(label)
    assert classes.index.is_unique and set(classes.index)==set(a.parent)
    a['family']=a.parent.map(classes)
    a['photo_only']=a.distance_source.eq('SDSS_photo')
    assert a.groupby('stage').family.apply(lambda s:s.eq('Ibc').sum()).to_dict()=={'development':123,'evaluation':107}
    return a
Z=norm.ppf(.975)
def wilson(x,n):
    if n==0:return np.nan,np.nan,np.nan
    p=x/n
    center=(p+Z*Z/(2*n))/(1+Z*Z/n)
    half=Z*np.sqrt(p*(1-p)/n+Z*Z/(4*n*n))/(1+Z*Z/n)
    return p,max(0.,center-half),min(1.,center+half)
def diff(x,n,y,m):
    a,l,h=wilson(x,n);b,s,t=wilson(y,m)
    return a-b,a-b-math.hypot(a-l,t-b),a-b+math.hypot(h-a,b-s)
def stats(group,key):
    n=len(group)
    x=int(group[key].sum())
    p,l,h=wilson(x,n)
    return {key:x,key+'_rate':p,key+'_lo':l,key+'_hi':h}
def fields(frame):
    for name in ['all','stage','year','survey','stage_survey','year_survey','sparse']:
        if name=='all':yield name,'all',frame
        else:
            keys=name.split('_')
            for key,sub in frame.groupby(keys):
                val='/'.join(str(k) for k in (key if isinstance(key,tuple) else (key,)))
                yield name,val,sub
def rates(a):
    counts=[]
    contrasts=[]
    for subset,t in [('all',a),('exclude_imaging_flags',a[~a.contamination]),('supported_field',a[a.field_supported])]:
        for dim,val,part in fields(t):
            for cl in ['all']+CLASSES:
                f=part[part.family==cl] if cl!='all' else part
                out=dict(subset=subset,dimension=dim,value=val,family=cl,n=len(f))
                for flag in FLAGS:out.update(stats(f,flag))
                counts.append(out)
            for cl in CLASSES[1:]:
                i=part[part.family=='Ibc']
                k=part[part.family==cl]
                for flag in COMPARE:
                    x,n=int(i[flag].sum()),len(i)
                    y,m=int(k[flag].sum()),len(k)
                    d,l,h=diff(x,n,y,m)
                    risk=min(n,m)>=20 and abs(d)>=.10-1e-12
                    contrasts.append(dict(subset=subset,dimension=dim,value=val,control=cl,metric=flag,
                          ibc_yes=x,ibc_n=n,control_yes=y,control_n=m,gap=d,lo=l,hi=h,small_cell=min(n,m)<20,
                          material_gap=risk,interval_excludes_zero=bool(l>0 or h<0)))
    return pd.DataFrame(counts),pd.DataFrame(contrasts)
def standardized(a):
    # Direct common-support standardization. Newcombe bounds combined by MOVER with fixed mixture.
    data=[]
    for scope,t in [('all',a),('development',a[a.stage=='development']),('evaluation',a[a.stage=='evaluation'])]:
        for cl in CLASSES[1:]:
            strata=[]
            for _,g in t.groupby(['year','survey']):
                p=g[g.family=='Ibc']
                q=g[g.family==cl]
                if len(p) and len(q):strata.append((p,q))
            n=sum(len(p) for p,q in strata)
            m=sum(len(q) for p,q in strata)
            if n*m==0:continue
            weights=np.array([(len(p)+len(q))/(n+m) for p,q in strata])
            for flag in COMPARE:
                arr=np.array([diff(int(p[flag].sum()),len(p),int(q[flag].sum()),len(q)) for p,q in strata])
                d=weights@arr[:,0]
                lo=d-np.linalg.norm(weights*(arr[:,0]-arr[:,1]))
                hi=d+np.linalg.norm(weights*(arr[:,2]-arr[:,0]))
                data.append(dict(scope=scope,control=cl,metric=flag,strata=len(weights),ibc_n=n,controls_n=m,
                    ibc_standardized=weights@np.array([p[flag].mean() for p,q in strata]),
                    controls_standardized=weights@np.array([q[flag].mean() for p,q in strata]),
                    gap=d,lo=lo,hi=hi,material_gap=min(n,m)>=20 and abs(d)>=.10))
    return pd.DataFrame(data)
def offsets(a):
    cols=['associated','east_associated','west_associated','east_same_host','west_same_host']
    rng=np.random.default_rng(44886)
    outputs=[]
    for scope,t in [('all',a),('development',a[a.stage=='development']),('evaluation',a[a.stage=='evaluation']),
                    ('supported_field',a[a.field_supported]),('outside_support',a[~a.field_supported])]:
        if not len(t):continue
        x=t[cols].to_numpy(dtype=float)
        shifted=x[:,1:3].mean(axis=1)
        values=np.column_stack((x[:,0],shifted,x[:,0]-shifted,x[:,3:5].mean(axis=1)))
        draws=[]
        for _ in range(20):
            j=rng.integers(len(t),size=(100,len(t)))
            draws.append(values[j].mean(axis=1))
        ci=np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
        out={'scope':scope,'n':len(t),'east':int(x[:,1].sum()),'west':int(x[:,2].sum())}
        for j,k in enumerate(['actual','shifted','contrast','shifted_same_host']):
            out.update({k:values[:,j].mean(),k+'_lo':ci[0,j],k+'_hi':ci[1,j]})
        outputs.append(out)
    return pd.DataFrame(outputs)
def distance_summary(a):
    rng=np.random.default_rng(44886)
    out=[]
    for kind,col,mask in [('photo_all','photo_M_sigma68',a.photo_usable),('photo_preferred','M_sigma68',a.photo_only),
                          ('spec_preferred','M_sigma68',a.spec_usable),('all_preferred','M_sigma68',a.dist_available)]:
        for name,sel in [('all',a.index==a.index),('development',a.stage=='development'),('evaluation',a.stage=='evaluation')]+[(cl,a.family.eq(cl)) for cl in CLASSES]:
            vals=a.loc[mask&sel,col].to_numpy()
            if not len(vals):continue
            assert np.isfinite(vals).all()
            ci=np.quantile(np.median(vals[rng.integers(len(vals),size=(2000,len(vals)))],axis=1),[.025,.975])
            out.append(dict(distance=kind,subset=name,n=len(vals),median_sigma_M=np.median(vals),lo=ci[0],hi=ci[1]))
    return pd.DataFrame(out)
def main():
    c=check('audit.py')
    verify(D/'prelabel')
    a=pd.read_parquet(D/'prelabel/associations.parquet')
    allowed(a)
    a=labels(a,c)
    counts,gaps=rates(a)
    std=standardized(a)
    shifts=offsets(a)
    uncert=distance_summary(a)
    out=D/'audit'
    out.mkdir()
    write(out/'class_ledger.csv',a[['idx','parent','year','stage','survey','family']])
    write(out/'coverage.csv',counts)
    write(out/'gaps.csv',gaps)
    write(out/'standardized_gaps.csv',std)
    write(out/'shifted_positions.csv',shifts)
    write(out/'magnitude_uncertainty.csv',uncert)
    seal(out,n=len(a),prelabel_commit=LOCK,retrospective=True,fit=False,score=False)
    print(counts.query("subset=='all' and dimension=='all'")[['family','n','associated','ambiguous','apparent_hostless','unknown_coverage','unresolved_size','photo_usable','spec_usable','dist_available']].to_string(index=False))
if __name__=='__main__':main()
