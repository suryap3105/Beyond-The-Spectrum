"""Apply the single H0 coordinate rule. Do not load any outcome or model file."""
from base import *
from scipy.special import ndtr,ndtri
from catalogue import AS

def offset(ra,dec,arc):
    r,d=np.radians(ra),np.radians(dec)
    return r+np.arctan2(np.sin(arc/AS),np.cos(arc/AS)*np.cos(d)),np.arcsin(np.sin(d)*np.cos(arc/AS))
def geometry(a,geom,arc):
    r,d=offset(a.ra.to_numpy(),a.dec.to_numpy(),arc)
    ix=geom.idx.to_numpy(int)
    r,d=r[ix],d[ix]
    gr,gd=np.radians(geom.ra),np.radians(geom.dec)
    east=np.cos(d)*np.sin(r-gr)
    north=np.cos(gd)*np.sin(d)-np.sin(gd)*np.cos(d)*np.cos(r-gr)
    dot=np.sin(gd)*np.sin(d)+np.cos(gd)*np.cos(d)*np.cos(r-gr)
    sep=AS*np.arctan2(np.hypot(east,north),dot)
    psi=np.arctan2(east,north)-np.radians(geom.pa)
    dlr=sep*np.sqrt(geom.q*np.cos(psi)**2+np.sin(psi)**2/geom.q)/geom['size']
    return pd.DataFrame(dict(idx=ix,galrow=geom.index,sep=sep,d=dlr,merge_risk=geom.conflict_merge))
def associate(a,geom,arc,m):
    u=geometry(a,geom,arc)
    if not arc:assert np.max(abs(u.sep-geom.centre_sep))<1e-6
    sub=u[u.sep<=m['radius_arcsec']]
    candidates=sub[sub.d<=m['max_dlr']].sort_values(['idx','d','galrow'])
    ranks=candidates.groupby('idx').cumcount()
    best=candidates[ranks.eq(0)].set_index('idx')
    second=candidates[ranks.eq(1)].set_index('idx')
    v=pd.DataFrame(index=a.idx)
    v['plausible']=candidates.groupby('idx').size().reindex(a.idx,fill_value=0)
    v['best_d']=best.d
    v['second_d']=second.d
    v['closest_row']=best.galrow
    v['offset_arcsec']=best.sep
    v['merge_risk']=v.index.isin(candidates[candidates.merge_risk].idx)
    v['bad_size']=v.index.isin(sub[sub.d.isna()].idx)
    amb=v.merge_risk|(v.second_d<=v.best_d+np.maximum(m['ambiguity_min_gap'],(m['ambiguity_factor']-1)*v.best_d))
    v['status']=np.select([amb,v.plausible.gt(0),v.bad_size,a.field_supported.to_numpy()],
        ['ambiguous','associated','unresolved_size','apparent_hostless'],default='unknown_coverage')
    v['associated']=v.status.eq('associated')
    v['galrow']=v.closest_row.where(v.associated)
    return v.reset_index()
def distance(z,sd,apparent,par):
    good=np.isfinite(z+sd)&(z>0)&(sd>0)
    out=pd.DataFrame(index=z.index)
    mu=z[good].to_numpy()
    err=sd[good].to_numpy()
    x,w=np.polynomial.legendre.leggauss(40)
    low=ndtr(-mu/err)
    probs=np.array(par['quantiles'])
    pts=mu[:,None]+err[:,None]*ndtri(low[:,None]+(1-low[:,None])*probs)
    assert (pts>0).all()
    zz=pts[:,:,None]*(x+1)/2
    invE=(par['OmegaM']*(1+zz)**3+1-par['OmegaM'])**(-.5)
    lum=(1+pts)*par['c']/par['H0']*pts/2*(invE@w)
    dm=5*np.log10(lum)+25
    mags=apparent[good].to_numpy()[:,None]-dm[:,::-1]
    for key,vals in [('z',pts),('DM',dm),('M',mags)]:
        assert (np.diff(vals,axis=1)>0).all()
        for j,label in enumerate(['025','16','50','84','975']):out.loc[good,key+'_'+label]=vals[:,j]
        out.loc[good,key+'_sigma68']=(vals[:,3]-vals[:,1])/2
    return out

def features(a,g,par):
    chosen=g.reindex(a.galrow.to_numpy()).reset_index(drop=True)
    assert chosen.idx.notna().equals(a.associated)
    chk=a.associated
    assert (chosen.loc[chk,'idx'].values==a.loc[chk,'idx'].values).all()
    a['host_id']=chosen.sid
    a['host_source']=chosen.source
    a['normalized_offset']=a.best_d.where(chk)
    a['shape_measured']=chosen.shape_ok.eq(True)
    a['ambiguous']=a.status.eq('ambiguous')
    a['apparent_hostless']=a.status.eq('apparent_hostless')
    a['unknown_coverage']=a.status.eq('unknown_coverage')
    a['unresolved_size']=a.status.eq('unresolved_size')
    a['missing_host']=~chk
    a['sdss_host']=chosen.galaxy.notna()
    a['twomrs_host']=chosen.two_id.fillna('').ne('')
    sdss=a.sdss_host&a.SDSS_DR14_prior&~a.SDSS_DR14_overlap
    mrs=a.twomrs_host&a.TwoMRS_prior&~a.TwoMRS_overlap
    a['photo_reported']=sdss&chosen.pz.gt(0)&chosen.pz.le(1)
    photo=sdss&chosen.pz.between(*par['photo_z_bounds'])&chosen.pe.gt(0)&chosen.pe.le(par['max_photo_sigma'])&chosen.pc.eq(1)&chosen.nn.ge(96)
    a['photo_z']=chosen.pz.where(photo)
    a['photo_error']=chosen.pe.where(photo)
    a['photo_usable']=photo
    cz=chosen.mr_cz/par['c']
    ce=chosen.mr_err/par['c']
    ref=chosen.kind.fillna('').str.strip().eq('GALAXY')
    a['spec_reported']=(sdss&ref&chosen.sz.gt(0)&chosen.sz.le(1))|(mrs&cz.gt(0)&cz.le(1))
    rel=(pd.Timestamp(a.SDSS_DR14_release.iloc[0])-pd.Timestamp('1858-11-17')).days
    s=sdss&ref&chosen.zw.eq(0)&chosen.sz.gt(0)&chosen.sz.le(1)&chosen.se.gt(0)&chosen.se.lt(.02)&chosen.specmjd.between(1,rel-1)
    b=mrs&cz.gt(0)&cz.le(1)&ce.gt(0)&ce.lt(.02)
    a['conflicting_spec']=s&b&((chosen.sz-cz).abs()>np.maximum(.003,5*np.hypot(chosen.se,ce)))
    spec=(s|b)&~a.conflicting_spec
    a['spec_z']=chosen.sz.where(s,cz).where(spec)
    a['spec_error']=chosen.se.where(s,ce).where(spec)
    a['spec_usable']=spec
    a['distance_source']=np.select([spec&s,spec&b,photo],['SDSS_spec','2MRS_spec','SDSS_photo'],default='missing')
    a['dist_available']=a.distance_source.ne('missing')
    a['z_host']=a.spec_z.where(spec,a.photo_z)
    a['z_sigma']=np.where(spec,np.hypot(a.spec_error,par['velocity_sigma']/par['c']),a.photo_error)
    assert a.z_host.notna().equals(a.dist_available)
    assert not (a.dist_available&~a.associated).any()
    a=pd.concat([a,distance(a.z_host,a.z_sigma,a.apparent_peak,par),
                 distance(a.photo_z,a.photo_error,a.apparent_peak,par).add_prefix('photo_')],axis=1)
    optical=sdss&chosen.g.between(0,35)&chosen.r.between(0,35)&chosen.ag.between(0,10)&chosen.ar.between(0,10)&chosen.err_g.between(0,.5)&chosen.err_r.between(0,.5)
    a['g_minus_r']=(chosen.g-chosen.ag-chosen.r+chosen.ar).where(optical)
    a['log_r_luminosity_proxy']=(-.4*(chosen.r-chosen.ar-a.DM_50-4.65)).where(optical)
    a['color_available']=a.g_minus_r.notna()
    a['luminosity_available']=a.log_r_luminosity_proxy.notna()
    return a

def main():
    c=check('match.py','catalogue.py')
    verify(D/'prefix')
    verify(D/'cones')
    a=pd.read_parquet(D/'prefix/events.parquet')
    allowed(a)
    assert a.index.equals(pd.RangeIndex(len(a)))
    g=pd.read_parquet(D/'cones/galaxies.parquet')
    field=pd.read_csv(D/'cones/field.csv').set_index('idx')
    a['nearby_sources']=a.idx.map(field.nearby_sources)
    assert a.nearby_sources.notna().all()
    a['field_supported']=a.nearby_sources.gt(0)
    geom=g[['idx','ra','dec','centre_sep','pa','q','size','conflict_merge']]
    # No redshift, apparent peak or brightness is passed to the position matcher.
    central=a[['ra','dec','idx','field_supported']]
    for arc in c['match']['offsets_arcsec']:
        assignment=associate(central,geom,arc,c['match'])
        assert assignment.idx.equals(a.idx)
        if arc==0:a=a.join(assignment.drop(columns='idx'))
        else:
            col='east' if arc>0 else 'west'
            a[col+'_associated']=assignment.associated
            a[col+'_same_host']=(assignment.galrow==a.galrow)&assignment.associated&a.associated
    a=features(a,g,c['distance'])
    assert not any(k in a for k in ['label','family','score','catalog','admitted','automatic','protected'])
    assert not (a.twomrs_host&~a.TwoMRS_prior).any()
    out=D/'prelabel'
    out.mkdir()
    a.to_parquet(out/'associations.parquet',index=False)
    write(out/'event_audit.csv',a.drop(columns=['closest_row','galrow']))
    seal(out,n=len(a),locked_before_class_lookup=True,matched=int(a.associated.sum()),contamination=int(a.contamination.sum()),
        cone_receipt=digest(D/'cones/receipt.json'),prefix_receipt=digest(D/'prefix/receipt.json'))
    print('Locked',len(a),'pre-label assignments and uncertainties.')
if __name__=='__main__':main()
