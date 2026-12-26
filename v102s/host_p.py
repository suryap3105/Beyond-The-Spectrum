"""Historical association hypotheses. Neither transient labels nor transient redshifts are loaded into the matcher."""
from sky_p import *
sys.path.append(str(D))
import infrared
from scipy.spatial import cKDTree
def xyz(ra,dec):
    a,b=np.deg2rad(ra),np.deg2rad(dec)
    return np.column_stack([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)])
def mjd(s):return (pd.Timestamp(s)-pd.Timestamp("1858-11-17")).days
def arc(a,b):return np.rad2deg(2*np.arcsin(np.linalg.norm(a-b,axis=1)/2))*3600
def nearby(x):
    raw=gzip.decompress(infrared.path.read_bytes())
    assert hashlib.sha256(raw).hexdigest()==json.loads((D/'sources/2mrs.json').read_text())['raw_sha256']
    z=infrared.read_table(raw)
    sky=xyz(x.ra,x.dec); cat=xyz(z.RAJ2000,z.DEJ2000)
    pairs=cKDTree(sky).sparse_distance_matrix(cKDTree(cat),2*np.sin(np.deg2rad(45/3600)/2),output_type='coo_matrix')
    y=z.iloc[pairs.col].copy()
    a=pd.DataFrame(dict(idx=pairs.row,galaxy='2MASS:'+y.ID.str.strip().values,ra=y.RAJ2000.values,dec=y.DEJ2000.values,
        radius=10**y.Riso.values*np.sqrt(y['b/a'].values),sep=arc(sky[pairs.row],cat[pairs.col]),
        iz=y.cz.values/299792.458,ie=y.e_cz.values/299792.458,ref=y.r_cz.values,infrared_id=y.ID.values))
    return a
def candidates(x):
    import supplement as sv
    old=pd.read_csv(D/'sources/coordinates.csv',index_col=0,float_precision='round_trip')
    sv.target_frame=sv.missing()
    assert (S/'supplement.done').exists() and int((S/'supplement.done').read_text())==len(range(0,len(sv.target_frame),36))
    checks=json.loads((D/'reproduction.json').read_bytes())['sha256']
    data=[]
    for h,base,step in [(old,D/'sources/dr14',38),(sv.target_frame,S/'supplement',36)]:
        loc=x.index.get_indexer(h.index)
        good=loc>=0
        delta=arc(xyz(x.ra,x.dec)[loc[good]],xyz(h.ra,h.dec)[good])
        assert delta.max()<4.9
        for j in range(0,len(h),step):
            f=base/f'q{j:05}.json.gz'
            assert f.exists()
            if step==38:assert hashlib.sha256(f.read_bytes()).hexdigest()==checks[f.relative_to(ROOT).as_posix()]
            else:sv.send(j)
            r=json.loads(gzip.decompress(f.read_bytes()))
            for row in r['rows']:
                t=loc[int(row['idx'])]
                if t>=0:data.append({**row,'idx':t})
    a=pd.DataFrame(data)
    assert not a.duplicated(['idx','galaxy']).any()
    sky=xyz(x.ra,x.dec)
    delta=arc(sky[a.idx],xyz(a.ra,a.dec))
    assert max(abs(delta-a.sep))<5
    a['sep']=delta
    # All historical 45 arcsec searches contain the new 40 arcsec cones.
    a=a[a.sep<=40].reset_index(drop=True)
    b=nearby(x);b=b[b.sep<=40].reset_index(drop=True);keep=[]
    both=[]
    groups=a.groupby('idx').indices
    for j,c in b.iterrows():
        ids=groups.get(c.idx,[])
        if len(ids):
            v=a.iloc[ids];t=arc(xyz(v.ra,v.dec),xyz(c.ra,c.dec))
            row=v.index[t.argmin()]
            if t.min()<=2.0 and row not in both:
                both.append(row)
                for key in ['iz','ie','ref','infrared_id']:a.loc[row,key]=c[key]
                continue
        keep.append(j)
    u=pd.concat([a,b.loc[keep]],ignore_index=True)
    u['object_id']=x.index[u.idx]
    u['n_candidates']=u.groupby('idx').galaxy.transform('size')
    radius=u.radius.where(u.radius.between(.3,90)).clip(.65,25)
    scale=np.hypot(.65*radius,.45)
    rho=(u.n_candidates+2)/(np.pi*40**2)
    likelihood=np.exp(-.5*(u.sep/scale)**2)/(2*np.pi*rho*scale**2)
    u['offset_norm']=u.sep/radius
    u['score']=likelihood.fillna(0.)
    den=u.groupby('idx').score.transform('sum')+0.5
    u['assoc_weight']=u.score/den
    u['null_weight']=.5/den
    u=u.sort_values(['idx','assoc_weight','sep','galaxy'],ascending=[True,False,True,True])
    u['rank']=u.groupby('idx').cumcount()+1
    u['rival_weight']=u.groupby('idx').assoc_weight.shift(-1).fillna(0.)
    u['accepted']=(u['rank']==1)&(u.assoc_weight>=.80)&(u.offset_norm<=2)&(u.sep<=30)
    # Quality cuts apply only after ranking. No promotion of a lower-ranked galaxy when a distance is missing.
    sp=u.kind.eq('GALAXY')&u.zw.eq(0)&u.specmjd.between(40000,mjd('2017-08-01'))&u.se.between(1e-9,.001)&u.sz.between(.003,.30)
    ir=u.ie.between(1e-9,.001)&u.iz.between(.003,.30)
    ph=u.nn.gt(95)&u.pz.between(.006,.30)&u.pe.between(.0001,.05)&(u.pe<=.5*u.pz)&u.r.le(21.5)
    u['discordant']=sp&ir&((u.sz-u.iz).abs()>.003)
    u['spec_z']=u.sz.where(sp,u.iz.where(ir)).mask(u.discordant)
    u['spec_e']=np.hypot(u.se.where(sp,u.ie.where(ir)),300/299792.458).mask(u.discordant)
    u['photo_z']=u.pz.where(ph&~u.discordant)
    u['photo_e']=np.hypot(u.pe.clip(lower=.01),300/299792.458).where(ph&~u.discordant)
    u['z']=u.spec_z.fillna(u.photo_z)
    u['ze']=u.spec_e.fillna(u.photo_e)
    u['source']=np.select([u.discordant,sp,ir,ph],['conflict','SDSS_spec','2MRS','SDSS_photo'],default='none')
    u['release_bound']=mjd('2017-09-20')
    p=u.groupby('idx').assoc_weight.sum()+u.groupby('idx').null_weight.first()
    assert np.allclose(p,1.)
    return u
def main():
    R.mkdir(exist_ok=True)
    from limits_p import roster
    x=roster()
    assert x.index.is_unique
    u=candidates(x)
    u.to_csv(R/'candidates.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    top=u[u['rank']==1].set_index('object_id').reindex(x.index)
    alt=u[u['rank']==2].set_index('object_id').reindex(x.index)
    for col in ['galaxy','z','ze','sep']:top['second_'+col]=alt[col]
    top['accepted']=top.accepted.eq(True)
    top.loc[top.galaxy.isna(),'null_weight']=1.
    top['match_time_utc']=now()
    top['association_receipt_mjd']=np.nan
    top['live_eligible']=False
    top['cohort']=x.cohort
    top['distance_available']=top.accepted&top.z.notna()
    top.to_csv(R/'hosts.csv')
    (R/'galaxies.done').write_text(str(len(top)))
    print('Candidates',len(u),'ambiguous or rejected',sum(top.galaxy.notna()&~top.accepted),'accepted',sum(top.accepted),flush=True)
    print(pd.crosstab(top.cohort,top.source.where(top.distance_available,'none')))
if __name__=='__main__':main()
