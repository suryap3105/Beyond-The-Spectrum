"""Historical validation only. Epoch, rise time and redshift are never fitted predictors."""
from published_c import *
from measure_c import pairs,profile,pack
from linkage import protect
def screen():
    def lines(stem):
        p=S/(stem+'_mrt.txt')
        assert B.sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
        return [s for s in p.read_text().splitlines() if s.startswith('ZTF18')]
    a=pd.DataFrame([dict(object_id=s[:12],ra=float(s[13:24]),dec=float(s[25:35]),parent=s[36:45].strip()[2:].lower(),ebv=float(s[123:129])) for s in lines('apjab4cf5t3')]).set_index('object_id')
    m=pd.DataFrame([dict(object_id=s[:12],z=float(s[24:30]),rise=float(s[37:42]),reliable=s[97]=='y',normal=s[99]=='y') for s in lines('apjabb13bt3')]).set_index('object_id')
    assert len(m)==len(a)==127 and m.index.is_unique and a.index.is_unique
    a['aliases']=a.index+'|'+a.parent;a['alias_list']='';a['old']=False;a['conflict']=False;a['unusable']=True;a['truth']='';a['bound']=np.nan;a['early_record']=False;a['complete_followup']=False
    a=protect(a)
    h=records()
    # Known training matches can enter a separate diagnostic. All protected or disputed matches remain excluded.
    a['prior']=a.index.isin(h.index)&a.parent.eq(h.parent.reindex(a.index))
    a=a[~a.veto|(a.prior&~a.hit_protected&~a.hit_v97&~a.hit_archive&~a.peer&~a.hit_other)].copy()
    assert not (a.hit_protected|a.hit_archive|a.hit_v97|a.hit_other).any()
    assert B.sha(S/'dr2_epochs.csv')==json.loads((S/'dr2_epochs.json').read_text())['sha256']
    t=pd.read_csv(S/'dr2_epochs.csv',index_col='ztfname')
    assert t.index.is_unique
    return a.join(m).join(t)
def photometry(ids):
    with tarfile.open(S/'yao2019.tar.gz','r:gz') as t:
        with fits.open(io.BytesIO(t.extractfile('table5.fits').read())) as f:
            a=pd.DataFrame({k:np.array(f[1].data[k],dtype=str if k=='ZTF Name' else float) for k in f[1].columns.names})
    a=a[a['ZTF Name'].isin(ids)&a.filterid.isin([1,2])&(a.C>-990)&(a['sqrt(chi2_nu)']>0)&(a.fmcmc_unc>0)].copy()
    scale=10**(.4*(27.5-a.zp));a['flux']=(a.fmcmc-a.C)*scale
    a['err']=np.hypot(a.fmcmc_unc*scale*a['sqrt(chi2_nu)'].clip(lower=1),.4*np.log(10)*a.zp_unc*a.flux)
    a['mjd']=a.JD-2400000.5;a['night']=np.floor(a.mjd);a['band']=a.filterid-1
    a['w']=a.err**-2;a['wt']=a.mjd*a.w;a['wf']=a.flux*a.w
    v=a.groupby(['ZTF Name','night','band'])[['w','wt','wf']].sum().reset_index()
    v['mjd']=v.wt/v.w;v['flux']=v.wf/v.w;v['err']=v.w**-.5
    return {k:g.sort_values('mjd')[['mjd','band','flux','err']].to_numpy(float) for k,g in v.groupby('ZTF Name')}
def main():
    verify()
    a=screen();photo=photometry(a.index);rows=[]
    for k,r in a.iterrows():
        if k not in photo:continue
        v=photo[k];t,b,f,e=v.T
        det=t[f>=5*e]
        # Require confirmation on a separate night within four days. No published epoch enters selection.
        valid=[u for u in det if np.any((np.floor(det)>np.floor(u))&(det<=u+4))]
        if not valid:continue
        start=valid[0]
        d=v[(t>=start)&(t<=start+90)]
        lower=(t<start-2/86400)&(t>=start-60)&(abs(f)<5*e)
        l=np.column_stack([t[lower]-start,b[lower],5*e[lower]])
        # Real sparse simulation, at most 8 visits on five trigger-relative nights.
        keep=[0];used=[np.floor(start)]
        for dt in [6,12,20,34]:
            j=np.flatnonzero(~np.isin(np.floor(d[:,0]),used)&(abs(d[:,0]-start-dt)<=3))
            if not len(j):continue
            best=j[np.argmin(abs(d[j,0]-start-dt))];night=np.floor(d[best,0]);used.append(night)
            if dt==34:keep.append(best)
            else:keep.extend(np.flatnonzero(np.floor(d[:,0])==night))
        sparse=d[np.sort(keep)]
        if not B.usable(sparse):continue
        assert len(sparse)<=8
        unused=d[~np.isin(np.floor(d[:,0]),used)]
        peak=np.nan;ref=np.nan
        # Independent peak proxy on disjoint dates. Use the median color of high S/N pairs around the brightest r nights.
        if len(unused):
            z=unused[unused[:,2]>=10*unused[:,3]]
            red=z[z[:,1]==1]
            if len(red)>=4 and len(z):
                peak=np.median(red[np.argsort(-red[:,2])[:3],0])
                match=pairs(z,r.ebv)
                match=match[abs(match[:,0]+z[0,0]-peak)<=4]
                if len(match)>=2:ref=np.median(match[:,1])
        fit=profile(sparse,l,r.ebv)
        block=pack(sparse,l,r.ebv,fit)
        fl=r.t0-r.rise*(1+r.z)
        rows.append(dict(object_id=k,prior=r.prior,normal=r.normal,reliable=r.reliable,trigger=start,
             n=len(sparse),nlimit=len(l),n_unused=len(unused),onset_reference=fl,t0err=r.t0_err,
             bare=start-fit[0,0],censored=start-fit[1,0],lo=start-fit[1,29],hi=start-fit[1,28],
             color_reference=ref,model_color=fit[1,8],local_color=block['anchored'][0],reference_peak=peak,estimated_peak=start+fit[1,2]))
    y=pd.DataFrame(rows)
    print('Veto-cleared',len(a),'usable',len(y),'prior',y.prior.sum())
    dump(y,'paper_comparison')
    allrows=[]
    for name,mask in [('all',np.ones(len(y),bool)),('outside_joined',~y.prior),('reliable',y.reliable&y.normal),('outside_reliable',~y.prior&y.reliable&y.normal)]:
        for field in ['bare','censored','model_color','local_color','estimated_peak']:
            target='onset_reference' if field in ('bare','censored') else ('reference_peak' if field=='estimated_peak' else 'color_reference')
            z=y[mask].dropna(subset=[target,field])
            diff=z[field]-z[target]
            allrows.append(dict(group=name,field=field,n=len(z),bias=diff.median(),mae=diff.abs().mean(),median_abs=diff.abs().median(),range_coverage=z.onset_reference.between(z.lo,z.hi).mean() if field=='censored' else None))
    x=pd.DataFrame(allrows)
    dump(x,'paper_metrics')
    print(x.round(4).to_string(index=False))
if __name__=='__main__':main()
