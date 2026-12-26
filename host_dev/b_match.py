"""One STRM blind assignment pass. Preserve as-of and retrospective values separately."""
from ab import *
from match import associate,geometry,distance
from catalogue import sphere,angle,AS,near_2mrs
from scipy.spatial.distance import cdist
import sys
def attach(g,s):
    pairs=[]
    lookup=s.groupby('idx').indices
    for i,z in g.groupby('idx'):
        if i not in lookup:continue
        w=s.iloc[lookup[i]]
        d=cdist(sphere(z.ra,z.dec),sphere(w.ra,w.dec))<=2*np.sin(1/AS)
        r,c=np.where(d & (d.sum(0)[None,:]==1)&(d.sum(1)[:,None]==1))
        pairs.extend(zip(z.index[r],w.index[c]))
    match=pd.Series(dict(pairs),dtype=float).reindex(g.index)
    return s.reindex(match.to_numpy()).reset_index(drop=True)
def main():
    a,h=before('b_match.py','H0B.sql','H0B_GEOMETRY.md','match.py','catalogue.py')
    verify(D/'cones')
    config=read(D/'H0_CONFIG.json');par=config['distance']
    raw=pinned(D/'cache/strm.csv',sys.argv[1])
    v=pd.read_csv(raw,dtype={'objID':str},na_values=['null','NULL','-999'],float_precision='round_trip')
    assert len(v)==int(sys.argv[2]) and v.idx.isin(a.idx).all()
    assert v.objID.str.fullmatch('[0-9]+').all()
    v=v.rename(columns={'raMean':'ra','decMean':'dec'})
    assert v.ra.between(0,360).all() and v.dec.between(-90,90).all()
    v['centre_sep']=angle(sphere(v.ra,v.dec),sphere(a.ra,a.dec)[v.idx.to_numpy(int)])
    outside=int((v.centre_sep>45).sum())
    v=v[v.centre_sep<=45].drop_duplicates().reset_index(drop=True)
    a['nearby']=a.idx.map(v.groupby('idx').objID.nunique()).fillna(0).astype(int)
    a['field_supported']=a.nearby.gt(0)
    a['nominal']=a.dec>=-30
    a['strm_release']='2020-10-08'
    a['timely']=a.trigger_utc.ge('2020-10-09')
    a['ps1_overlap']=(a.trigger_utc-pd.Timedelta(days=365)<pd.Timestamp('2014-04-01'))&(a.trigger_utc+pd.Timedelta(days=365)>=pd.Timestamp('2009-06-02'))
    assert (a.timely==a.stage.eq('evaluation')).all()
    g=v[v.sourceClass.str.strip().eq('GALAXY')].copy().reset_index(drop=True)
    g['conflict_merge']=g.duplicated(['idx','objID'],keep=False)
    g=g.drop_duplicates(['idx','objID']).reset_index(drop=True)
    xx,xy,yy=[g[k].astype(float) for k in ['rmomentXX','rmomentXY','rmomentYY']]
    dif=np.hypot(xx-yy,2*xy)
    ok=(xx+yy>dif)&(xx>0)&(yy>0)&xy.gt(-998)
    g['q']=np.sqrt(((xx+yy-dif)/(xx+yy+dif)).where(ok,1)).clip(.2,1)
    g['pa']=(90+np.rad2deg(.5*np.arctan2(2*xy,xx-yy))).where(ok,0)
    g['size']=g.rKronRad.where(g.rKronRad>0).clip(.8,15)
    primary=associate(a,g,0,config['match'])
    a=a.merge(primary,on='idx',validate='1:1')
    for k,n in [(25,'east'),(-25,'west')]:
        shifted=associate(a,g,k,config['match'])
        a[n]=shifted.associated
        a[n+'_same']=shifted.galrow.eq(a.galrow)
    a['ambiguous']=a.status.eq('ambiguous')
    # Accept spectra only for isolated galaxy-to-galaxy coincidences.
    s=pd.read_parquet(D/'cones/galaxies.parquet')
    sd=attach(g,s[s.galaxy.notna()].reset_index(drop=True))
    mr=attach(g,near_2mrs(a,config['sources']['TwoMRS']).reset_index(drop=True))
    t=(pd.Timestamp('2017-07-31')-pd.Timestamp('1858-11-17')).days
    valid=sd.kind.fillna('').str.strip().eq('GALAXY')&sd.zw.eq(0)&sd.sz.gt(0)&sd.sz.le(1)&sd.se.gt(0)&sd.se.lt(.02)&sd.specmjd.between(1,t-1)
    z=mr.mr_cz/par['c'];err=mr.mr_err/par['c']
    two=z.gt(0)&z.le(1)&err.gt(0)&err.lt(.02)
    bad=valid&two&((sd.sz-z).abs()>np.maximum(.003,5*np.hypot(sd.se,err)))
    g['spec_z']=sd.sz.where(valid,z).where((valid|two)&~bad)
    g['spec_err']=sd.se.where(valid,err).where((valid|two)&~bad)
    g['spec_source']=np.select([bad,valid,two],['conflict','SDSS','2MRS'],default='none')
    g['photo_z']=g.z_phot.where(g.extraZ.eq(0)&g.z_phot.between(.001,1)&g.z_photErr.gt(0)&g.z_photErr.le(.1))
    g['photo_err']=g.z_photErr.where(g.photo_z.notna())
    chosen=g.reindex(a.galrow.to_numpy()).reset_index(drop=True)
    assert (chosen.idx.notna()==a.associated).all()
    for f in ['objID','photo_z','photo_err','spec_z','spec_err','spec_source','rKronMag','gKronMag']:
        a[f]=chosen[f]
    a['photo']=a.photo_z.notna();a['spec']=a.spec_z.notna()
    a['distance']=a.photo|a.spec
    a['z']=a.spec_z.fillna(a.photo_z)
    a['zerr']=np.hypot(a.spec_err,300/par['c']).fillna(a.photo_err)
    a=pd.concat([a,distance(a.z,a.zerr,a.apparent_peak,par)],axis=1)
    a['asof_host']=a.associated&a.timely&~a.ps1_overlap
    a['asof_z']=a.z.where(a.asof_host)
    a['asof_M']=a.M_50.where(a.asof_host)
    allowed(a)
    out=D/'b_prelabel';out.mkdir()
    v.to_parquet(out/'cones.parquet',index=False)
    g.to_parquet(out/'galaxies.parquet',index=False)
    a.to_parquet(out/'audit.parquet',index=False)
    write(out/'event_audit.csv',a)
    finish(out,raw_hash=sys.argv[1],job=int(sys.argv[3]),raw_n=int(sys.argv[2]),beyond_radius=outside,galaxies=len(g),parents=len(a),timely=int(a.timely.sum()))
    print('Sealed',len(a),'events',len(g),'galaxies')
if __name__=='__main__':main()
