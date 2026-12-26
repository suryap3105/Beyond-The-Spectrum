from host import *
from match import distance
from catalogue import sphere,AS
from scipy.spatial import cKDTree
def dated(a,g):
    verify(D/'cones')
    s=pd.read_parquet(D/'cones/galaxies.parquet')
    s=s[s.galaxy.notna()].reset_index(drop=True)
    def xyz(frame):return np.c_[sphere(frame.ra,frame.dec),frame.idx.to_numpy(float)]
    pairs=cKDTree(xyz(g)).sparse_distance_matrix(cKDTree(xyz(s)),2*np.sin(1/AS),output_type='coo_matrix')
    r,c=pairs.row,pairs.col
    keep=(np.bincount(r)[r]==1)&(np.bincount(c)[c]==1)
    ix=pd.Series(c[keep],index=r[keep]).reindex(g.index)
    v=s.reindex(ix.to_numpy()).reset_index(drop=True)
    assert v.idx.isna().where(v.idx.isna(),v.idx.eq(g.idx)).all()
    t=(pd.Timestamp('2017-07-31')-pd.Timestamp('1858-11-17')).days
    valid=(v.kind.fillna('').str.strip().eq('GALAXY')&v.zw.eq(0)&v.sz.gt(0)&v.sz.le(1)&v.se.gt(0)&v.se.lt(.02)&
           v.specmjd.between(1,t-1)&v.specmjd.lt(np.floor(g.idx.map(a.start)))&g.spec_source.eq('SDSS')&
           ~v.conflict_merge.eq(True)&~g.conflict_merge&~v.repeated_spec.eq(True))
    g['dated_z']=v.sz.where(valid);g['dated_error']=v.se.where(valid)
    g['spec_mjd']=v.specmjd.where(valid);g['gal_spectrum']=v.specid.where(valid)
    np.testing.assert_allclose(g.dated_z[valid],g.spec_z[valid])
    return g
def match(a,g):
    both=g[g.dated_z.notna()&g.photo_z.notna()&g.rKronMag.between(0,35)].copy()
    hosts=both[both.index.isin(a.galrow.dropna())].drop_duplicates('objID').reset_index(drop=True)
    bg=both[~both.objID.isin(a.objID.dropna())&both.centre_sep.between(20,45)].drop_duplicates('objID').reset_index(drop=True)
    assert not set(hosts.objID)&set(bg.objID)
    rng=np.random.default_rng(8696117)
    mag,z,field=bg.rKronMag.to_numpy(),bg.dated_z.to_numpy(),bg.idx.to_numpy()
    choices={}
    for i,r in hosts.iterrows():
        possible=(np.abs(mag-r.rKronMag)<=.5)&(abs(z-r.dated_z)<=.01*(1+r.dated_z))&(field!=r.idx)
        choices[i]=np.flatnonzero(possible)
    used=set();pairs=[]
    for i in sorted(rng.permutation(len(hosts)),key=lambda i:len(choices[i])):
        opts=[j for j in choices[i] if j not in used]
        if not opts:continue
        j=int(rng.choice(opts));used.add(j)
        pairs.append((i,j))
    assert len(pairs)>0
    cols=['objID','idx','rKronMag','spec_mjd','dated_z','photo_z','photo_err']
    out=pd.concat([f.loc[[p[j] for p in pairs],cols].reset_index(drop=True).add_prefix(n+'_') for j,(n,f) in enumerate([('host',hosts),('control',bg)])],axis=1)
    out['stage']=out.host_idx.map(a.stage)
    for n in ['host','control']:
        out[n+'_resid']=(out[n+'_photo_z']-out[n+'_dated_z'])/(1+out[n+'_dated_z'])
    return out,len(hosts),len(bg)
def compute(pairs):
    rng=np.random.default_rng(1472026)
    rows=[]
    for scope,data in [('all',pairs),*list(pairs.groupby('stage'))]:
        n=len(data)
        draw=np.vstack([np.arange(n),rng.integers(0,n,size=(2000,n))])
        v=data.host_resid.to_numpy()[draw];b=data.control_resid.to_numpy()[draw]
        for label,func in [('median_abs',lambda x:np.median(abs(x),axis=1)),('mean_abs',lambda x:abs(x).mean(1)),
              ('signed_median',lambda x:np.median(x,axis=1)),('catastrophic',lambda x:(abs(x)>.15).mean(1)),
              ('rKronMag',lambda x:x.mean(1)),('dated_z',lambda x:x.mean(1))]:
            if label in ('rKronMag','dated_z'):
                a1,a2=[func(data[key+'_'+label].to_numpy()[draw]) for key in ['host','control']]
            else:a1,a2=func(v),func(b)
            for group,arr in [('host',a1),('control',a2),('difference',a1-a2)]:
                rows.append([scope,n,label,group,arr[0],*np.quantile(arr[1:],[.025,.975])])
        wins=(abs(v)<abs(b)).mean(1)
        rows.append([scope,n,'win_rate','host',wins[0],*np.quantile(wins[1:],[.025,.975])])
    return pd.DataFrame(rows,columns=['scope','n','metric','group','value','low','high'])
def main():
    orig,h=setup('photo_screen.py','match.py','catalogue.py')
    a=pd.read_parquet(D/'b_prelabel/audit.parquet')
    assert a.parent.equals(orig.parent) and not a.ps1_overlap.any()
    g=dated(a,pd.read_parquet(D/'b_prelabel/galaxies.parquet'))
    pairs,nh,nb=match(a,g)
    stats=compute(pairs)
    primary=stats.query("scope=='all' and group=='difference' and metric=='median_abs'").iloc[0]
    host=g.reindex(a.galrow.to_numpy()).reset_index(drop=True)
    assert (host.objID.dropna()==a.objID.dropna()).all()
    f=a[['idx','parent','year','stage','timely','objID','associated','photo_z','photo_err']].copy()
    for c in ['dated_z','dated_error','spec_mjd','gal_spectrum']:f[c]=host[c]
    f['method']=np.select([f.dated_z.notna(),f.photo_z.notna()],['SDSS_dated','PS1_STRM'],default='missing')
    f['redshift']=f.dated_z.fillna(f.photo_z)
    f['sigma_z']=np.hypot(f.dated_error,300/299792.458).fillna(f.photo_err)
    m=distance(f.redshift,f.sigma_z,a.apparent_peak,read(D/'H0_CONFIG.json')['distance'])
    f['peak_abs']=m.M_50;f['peak_err']=m.M_sigma68
    r=host.rKronMag.where(host.rKronMag.between(0,35))
    blue=host.gKronMag.where(host.gKronMag.between(0,35))
    f['gr']=blue-r
    f['luminosity']=-.4*(r-m.DM_50-4.65)
    f['dlr']=a.best_d.where(a.associated)
    f['missing_host']=(~f.associated).astype(int)
    assert not f.loc[~f.associated,'redshift':'dlr'].notna().any().any()
    out=D/'leak';out.mkdir()
    write(out/'pairs.csv',pairs);write(out/'screen.csv',stats)
    f.to_parquet(out/'host_features.parquet',index=False)
    write(out/'sources.csv',f.groupby(['stage','method']).size().rename('n').reset_index())
    complete(out,hosts=nh,background=nb,matched=len(pairs),possible_overlap=bool(primary.value<0),upper_below_zero=bool(primary.high<0))
    print(nh,nb,len(pairs))
    print(stats.query("scope=='all' and metric in ['median_abs','win_rate','dated_z','rKronMag']").to_string(index=False))
if __name__=='__main__':main()
