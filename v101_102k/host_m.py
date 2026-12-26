"""Distance evidence is archival only unless a receipt is documented. Never train with transient redshift."""
from math_m import *
def matches(h):
    b=pd.read_csv(R/'v102s/results/hosts.csv',low_memory=False).set_index('object_id').loc[h.index]
    a=pd.read_csv(K/'hosts.csv').set_index('oid').loc[h.index]
    assert b.cohort.eq('development').all()
    g=viz('glade').rename(columns={'RAJ2000':'ra','DEJ2000':'dec'})
    assert g.Flag2.eq(3).all() and len(g)>39000
    tree=cKDTree(sky(g));controls=[]
    for dr in (0,.25,-.25,.5,-.5):
        v=h.assign(ra=(h.ra+dr)%360)
        sep,idx=tree.query(sky(v),2);r,s=sep.T*206265
        candidate=(r<=5)&(s>20)&(h.trigger.to_numpy()>58331)
        controls.append(dict(shift=dr,near=sum(candidate),sparse=sum(candidate&~h.quality)))
        if not dr:
            near=candidate;d=g.iloc[idx[:,0]].copy();d.index=h.index;offset=r
    table(controls,'chance')
    # Check GLADE against the original ranked candidate. Never promote an alternative if they disagree.
    distance=np.linalg.norm(sky(b)-sky(d),axis=1)*206265
    src=b.source.isin(['SDSS_spec','2MRS'])&b.spec_z.between(.003,.20)&(b.release_bound<h.trigger)
    conflict=(near&src&((abs(b.spec_z-d.z)>.003)|(distance>2)))|a.conflict|b.discordant.eq(True)
    consistent=near&(distance<=2)&(abs(b.spec_z-d.z)<=.003)
    # Retain the pre-existing high-confidence acceptance criterion and audit very close, isolated candidates separately.
    core=src&b.accepted&~conflict
    strict=core&(b.rival_weight<.10)&(b.offset_norm<=1.5)&(b.spec_e/b.spec_z<=.12)
    aperture=(b.sep<2)&(b.offset_norm<.5)&(b.rival_weight<.025)&(b.assoc_weight>=.6)&(b.spec_e/b.spec_z<=.12)
    extended=src&~conflict&(strict|aperture|(consistent&(b.rival_weight<.05)&(b.offset_norm<1)&(b.spec_e/b.spec_z<=.12)))
    alt=near&~conflict&((distance<=2)|b.galaxy.isna())&(d.z>.0125)&~extended&~src&(~b.z.notna()|(abs(b.z-d.z)<.003))
    out=pd.DataFrame(dict(oid=h.index,source=b.source,assoc=b.assoc_weight,rival=b.rival_weight,sep=b.sep,offset=b.offset_norm,prior=b.accepted,conflict=conflict,
        glade_near=near,glade_sep=offset,glade_z=d.z,glade_consistent=consistent,strict=strict,extended=extended,extra=extended&~core,archive=extended|alt,
        z=b.spec_z.where(extended,d.z.where(alt)),err=b.spec_e.where(extended,.0015).where(extended|alt),
        live=extended&b.live_eligible&(b.association_receipt_mjd<=h.trigger),receipt=b.association_receipt_mjd))
    assert not out.live.any() and not (out.archive&conflict).any()
    return out
def run():
    check();h,y,sp,ref=data();p=h[sp];t=y[sp];m=len(t);host=matches(h)
    table(host,'hosts')
    hist=joblib.load(J/'views.joblib');curves=[hist[o]['H'] for o in h.index]
    base=np.load(J/'frozen.npz');inventory=j.csv('visits');ix=inventory[inventory.arm=='H'].set_index('oid').loc[p.index].idx.to_numpy()
    # Observed-frame brightest point, not an extrapolated peak or K-corrected luminosity.
    phot=np.stack([represent(c,e) for c,e in zip(curves,h.MWEBV)])
    z=host.z.to_numpy();se=host.err.to_numpy()
    dist=299792.458/70*z*(1+.775*z-.274*z*z)
    mag=phot[:,7]-25-5*np.log10(dist);err=5/np.log(10)*(1+1.55*z-.822*z*z)*se/(z*(1+.775*z-.274*z*z))
    out={};log=[]
    for k in range(5):
        tr,ca,th,te=roles(h,k);ok=ix>=0;cal=p.index.isin(h.index[ca])&ok;test=p.index.isin(h.index[te])&ok
        prior=base['p'+str(k)][np.maximum(0,ix)];cut=base['cut'+str(k)]
        for mode in ['strict','extended','archive','live']:
            flag=host[mode].to_numpy();u=tr[flag[tr]];active=flag[sp]
            # A pair of matched specialists, one with apparent and one with absolute brightness.
            for branch in ['availability','apparent','distance','marginal']:
                x=prior.copy();strength=0.
                support=sum(y[u]==2)
                if support>=5 and sum(cal&active&(t==2))>=1 and min(np.bincount(y[u],minlength=3))>=5:
                    W=phot[:,[4,5,6,7,12,18,21,22,23]].copy()
                    if branch=='availability':W=W[:,[0,1]]
                    if branch in ['distance','marginal']:W=np.c_[W,mag,err]
                    tx=encode(W,u);m0=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=6,random_state=51+k,n_jobs=1)
                    # Stratified Gaussian quadrature for host-distance error, equal total mass per subject.
                    ids=np.flatnonzero(active);ix0=np.flatnonzero(sp)[ids]
                    def sample(g):
                        if branch!='marginal':return tx(W[g]),1
                        from scipy.special import ndtri
                        r=np.stack([W[g].copy() for _ in range(9)])
                        r[:,:,-2]+=ndtri((np.arange(9)+.5)/9)[:,None]*err[g]
                        return tx(r.reshape(-1,W.shape[1])),9
                    A,n=sample(u);B0,_=sample(ix0)
                    m0.fit(A,np.tile(y[u],n),sample_weight=np.full(len(A),1/n))
                    pp=m0.predict_proba(B0).reshape(n,len(ids),3).mean(0)
                    new=prior.copy();new[ids]=pp
                    x,strength=pool(prior,new,t,cal&active)
                    x[~active]=prior[~active]
                record(out,mode+'_'+branch,m,test,decide(x[test],cut))
                log.append(dict(fold=k,mode=mode,branch=branch,n=len(u),ibc=support,ca=sum(cal&active),ca_ibc=sum(cal&active&(t==2)),test=sum(test&active),strength=strength))
    table(log,'host_fits');np.savez_compressed(D/'host_pred.npz',ids=p.index.to_numpy(str),**out)
    # External-label redshifts used only after all forecasts are persisted.
    truth=j.csv('redshift').set_index('oid').loc[h.index].z
    rows=[]
    for pop,v in [('all',np.ones(len(y),bool)),('sparse',sp)]:
        for mode in ['strict','extended','extra','archive','live']:
            u=v&host[mode].to_numpy();comp=u&np.isfinite(truth);delta=abs(host.z[comp]-truth[comp])
            rows.append(dict(pop=pop,mode=mode,n=sum(u),ibc=sum(u&(y==2)),ordinary=sum(u&h.subtype.isin(['SN Ib','SN Ic'])),comparison=sum(comp),med=delta.median(),discordant=sum(delta>.003)))
    print(table(rows,'host_quality').to_string(index=False))
if __name__=='__main__':run()
