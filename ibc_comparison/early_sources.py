"""Historical, disjoint event sets and signed ZTF flux. All time cuts use the original trigger."""
from pathlib import Path
import gzip,json,zipfile,io,tarfile
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
import joblib
from precision_metrics import cohort,DEST,CACHE
from precision_data import meta
from early_fetch import ROOT,HERE
from cohorts import sphere,screen,CUT,clip,POS

BASE=HERE.parent
V=BASE/'v10'
ZP=10**(.4*(27.5-23.90006562228223))

def objects():
    main=cohort()
    p,c=meta()
    flow=pd.read_csv(BASE/'oanet_0.9/results/flow.csv').dropna(subset=['ra','dec'])
    recorded=pd.read_csv(V/'features/cohort.csv',index_col='object_id')
    v=joblib.load(V/'inputs/visits.joblib')
    add=pd.read_csv(CACHE/'extra.csv',index_col='object_id')
    ref=pd.read_csv(BASE/'oanet_0.8/data/raw/BTS.csv',index_col='ZTFID')
    archive=recorded.loc[recorded.available_mjd.lt(CUT)&~recorded.protected&~recorded.overlaps_later&~recorded.ambiguous&
        ~recorded.parent.isin(flow.parent)&~recorded.index.isin(main.oid)&recorded.subtype.isin(POS|{'SN IIb'})].copy()
    assert not set(main.index)&set(add.parent)
    # Exclude aliases and positional duplicates against every prior input parent, including ATLAS.
    near=cKDTree(sphere(flow.ra,flow.dec)).query(sphere(archive.ra,archive.dec))[0]*206264.806
    archive=archive[(near>10)&~screen(sphere(archive.ra,archive.dec))]
    w=pd.read_csv(BASE/'v101_102r/sources/wise.csv',skipinitialspace=True)
    w=w[w['Obj. Type'].isin(POS|{'SN IIb'})].copy()
    w['parent']=w['IAU name'].str.replace(r'^SN\s*','',regex=True)
    h=pd.read_csv(V/'results/IIb_screen.csv',index_col='object_id')
    spec=pd.read_csv(V/'inputs/dataset_spec_pruned.csv',index_col='NAME')
    records=[]
    for oid,a in archive.iterrows():
        if oid not in ref.index or a.subtype!=ref.loc[oid,'type']:
            continue
        match=w[w.parent.eq(a.parent)]
        if len(match) and not match['Obj. Type'].eq(a.subtype).all():continue
        sources=[]
        if len(match):sources.append('spectral archive')
        if oid in spec.index and spec.loc[oid,'CLASS']==a.subtype:sources.append('spectroscopic catalog')
        if oid in h.index and h.loc[oid,'confirmed'] and a.subtype=='SN IIb':sources.append('Hinds')
        if not sources and oid not in add.index: continue
        data=clip(v[oid][0])
        if data is None or len(data)<3 or data[0,0]+90>=CUT:continue
        key=a.parent
        c[key]=data
        records.append(dict(parent=key,oid=oid,source='ZTF extra' if oid in add.index else 'ZTF additional',
            label=a.subtype,family=a.truth,start=data[0,0],status='train',n=len(data),survey='ZTF',ra=a.ra,dec=a.dec,
            z=a.redshift,catalog=a.redshift,ext0=3.3*a.MWEBV,ext1=2.29*a.MWEBV,
            corroboration=', '.join(sources) or 'historical supplement',y=int(a.truth=='Ibc'),zp=27.5))
    extra=pd.DataFrame(records).set_index('parent')
    atlas=p.query("survey=='ATLAS' and status=='train'").copy()
    atlas['source']='ATLAS'
    atlas['catalog']=atlas.z
    allrows=pd.concat([main.assign(source='core'),extra,atlas])
    tr=allrows[allrows.status.eq('train')]
    later=main[main.status.eq('later')]
    assert allrows.index.is_unique and tr.start.max()+90<later.start.min()
    assert not len(set(tr.oid.dropna())&set(later.oid))
    check=tr[tr.label.eq('SN IIb')|tr.family.eq('Ibc')].groupby(['source','family']).size()
    print('specialist pool',check.to_dict(),flush=True)
    allrows.to_csv(ROOT/'objects.csv')
    joblib.dump({k:c[k] for k in allrows.index},ROOT/'detections.joblib')
    return main,c,v

def all_forced(p,c,v,*,stop=21,destination=ROOT,supplement=()):
    # Pre-trigger epochs can be negative. Keep original detections in overlapping exposures.
    keys=p.set_index('oid').index
    rows=[]
    def record(oid,array,name):
        if not len(array):return
        frame=pd.DataFrame(array[:,:4],columns=['mjd','band','flux','error'])
        frame['oid']=oid
        frame['source']=name
        rows.append(frame)
    for k in keys:
        if k in v:record(k,v[k][1],'phase')
    for k,data,name in supplement:
        if k in keys:record(k,data,name)
    with zipfile.ZipFile(V/'inputs/Hinds_25_lcs.zip') as z:
        for name in z.namelist():
            if not name.endswith('_BTS_fnu.csv'):continue
            k=Path(name).name[:12]
            if k not in keys:continue
            a=pd.read_csv(io.BytesIO(z.read(name)))
            a=a[a['flags'].eq(0)&a.passband.isin(['ZTF_g','ZTF_r'])]
            record(k,np.c_[a.jd-2400000.5,a.passband.eq('ZTF_r'),a.fnu_microJy*ZP,a.fnu_microJy_unc*ZP],'Hinds')
    with zipfile.ZipFile(V/'inputs/sne_sources.zip') as z:
        for name in z.namelist():
            k=Path(name).stem
            if k not in keys:continue
            a=pd.read_csv(io.BytesIO(z.read(name)),comment='#')
            a=a[a['filter'].isin(['g.ztf','r.ztf'])]
            # Use uncorrected flux and fit our own strictly pre-discovery baseline.
            record(k,np.c_[a.JD-2400000.5,a['filter'].eq('r.ztf'),a.flux_org*ZP,a.flux_unc_org*ZP],'nuclear')
    with tarfile.open(V/'inputs/yse_dr1_zenodo.tar.gz') as ar:
        for f in ar:
            if not f.isfile() or not f.name.endswith('.snana.dat'):continue
            parent=Path(f.name).name.split('.')[0]
            if parent not in p.index:continue
            data=[]
            for line in ar.extractfile(f).read().decode().splitlines():
                if not line.startswith('OBS:'):continue
                r=line.split()
                if r[2] in ['X','Y'] and int(r[-1],0)==0:data.append([float(r[1]),int(r[2]=='Y'),float(r[4]),float(r[5])])
            record(p.loc[parent,'oid'],np.asarray(data),'YSE')
    m=p.reset_index().set_index('oid')
    a=pd.concat(rows,ignore_index=True)
    a['parent']=a.oid.map(m.parent)
    a['dt']=a.mjd-a.oid.map(m.start)
    assert 21<=stop<=90
    a=a[a.dt.between(-130,max(stop,30))&a.band.isin([0,1])&np.isfinite(a.flux)&np.isfinite(a.error)&a.error.gt(0)].copy()
    # Estimate a level on quiet nights, leaving the explosion search window out.
    def correct(g):
        u=g[g.dt<=-45]
        if len(u)<4:return (0.,0.)
        med=u.flux.median()
        err=np.maximum(u.error,1.4826*(u.flux-med).abs().median())
        u=u[(u.flux-med).abs()<4*err]
        if len(u)<3:return (0.,0.)
        w=u.error.values**-2
        base=w@u.flux.values/w.sum()
        return (base,np.sqrt(max(1.,w@np.square(u.flux.values-base)/(len(w)-1))/w.sum()))
    labels=['parent','source','band']
    offs=pd.DataFrame([(*k,*correct(g)) for k,g in a.groupby(labels)],columns=labels+['offset','offset_error'])
    a=a.merge(offs,on=labels)
    a['flux']-=a.offset
    a['error']=np.hypot(a.error,a.offset_error)
    a=a[a.dt.between(-40,stop)].copy()
    # One measurement per image within a few seconds, then reject exposures already represented.
    a=a.sort_values(['parent','band','mjd','error'])
    a=a[~a.groupby(['parent','band']).mjd.diff().lt(2/86400)]
    out=[]
    for (k,j),g in a.groupby(['parent','band']):
        raw=c[k]
        t=raw[raw[:,1]==j,0]
        if len(t):
            g=g[np.min(abs(g.mjd.values[:,None]-t),axis=1)>2/86400]
        if len(g):out.append(g)
    a=pd.concat(out,ignore_index=True)
    assert a.dt.between(-40,stop).all() and a.error.gt(0).all()
    a.to_parquet(destination/'forced.parquet')
    print('unique signed visits',len(a),a.parent.nunique(),'pre',a[a.dt<0].parent.nunique(),
          a.groupby('source').parent.nunique().to_dict(),flush=True)

def limits(p):
    ids=set(p.oid)
    frames=[]
    for folder in ['v102s/sources/tap','v102c/sources','v101_102a/sources','v101_102b/sources/depth',
                   'v101_102b/sources/tap','v101_102b/sources/more','v101_102d/sources/tap']:
        for path in sorted((BASE/folder).glob('*non_detection*.csv.gz')):
            q=pd.read_csv(path,usecols=['oid','mjd','fid','diffmaglim'])
            q=q[q.oid.isin(ids)]
            if len(q):frames.append(q)
    a=pd.concat(frames).drop_duplicates()
    a['dt']=a.mjd-a.oid.map(p.set_index('oid').start)
    a=a[a.dt.between(-60,-2/86400)&a.diffmaglim.between(15,24)&a.fid.isin([1,2])].copy()
    print('local upper limits',len(a),a.oid.nunique(),flush=True)
    a.to_parquet(ROOT/'upper_cache.parquet')
if __name__=='__main__':
    p,c,v=objects()
    all_forced(p,c,v)
    limits(p)
