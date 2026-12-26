"""Observed spectral line profiles and object-disjoint template controls. No light-curve labels at inference."""
import json,gzip,io,re,hashlib,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.ndimage import gaussian_filter1d,median_filter
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OA=ROOT.parent/'oanet_0.9'
G=2500*np.exp(np.log(4)*(np.arange(1024)+.5)/1024)
USE=(G>=4100)&(G<=7600)
W=G[USE]
BALMER=((W>=6100)&(W<=6750))|((W>=4530)&(W<=4990))
NARROW=[4102,4341,4861,4959,5007,6548,6563,6583,6717,6731]
C=299792.458
def read_flux(wave,flux,z,rest=False):
    x=np.asarray(wave,float)
    y=np.asarray(flux,float)
    if x.ndim!=1 or x.shape!=y.shape or (not rest and (not np.isfinite(z) or z<=-1)):return None
    w=x if rest else x/(1+z)
    good=np.isfinite(w)&np.isfinite(y)&(w>3710)&(w<8050)
    for line in NARROW:good&=abs(w-line)>15.
    if not rest:
        for i,j in [(6860,6930),(7580,7690),(5567,5587),(6290,6310)]:good&=(x<i)|(x>j)
    w,ix=np.unique(w[good],return_index=True)
    y=y[good][ix]
    if len(y)<85 or w[0]>4380 or w[-1]<7020:return None
    interior=w[(w>4350)&(w<7000)]
    if len(interior)<2 or np.max(np.diff(interior))>165:return None
    signal=np.interp(W,w,y)
    scale=np.quantile(abs(signal),.7)
    if not scale>0:return None
    a=median_filter(signal/scale,3)
    if (a>0).mean()<.80:return None
    r=a/np.maximum(gaussian_filter1d(a,32),.22)
    residual=r-gaussian_filter1d(r,1.4)
    noise=1.4826*np.median(np.abs(residual-np.median(residual)))
    if noise>.12:return None
    return r,noise

def line_data(r,z=0.,sigma=2.4):
    """Common Doppler shift of broad troughs. Apparent pEWs are blend measurements."""
    w=W/(1+z)
    vel=np.arange(4500.,18001.,250)
    factor=np.sqrt((1-vel/C)/(1+vel/C))
    sm=gaussian_filter1d(r,sigma)
    profiles=[]
    out={}
    for center,key in [(6562.8,'alpha'),(4861.33,'beta')]:
        b=np.median(sm[(w>=.916*center)&(w<=.936*center)])
        d=np.median(sm[(w>=1.014*center)&(w<=1.034*center)])
        flux=np.interp(center*factor,w,sm)
        baseline=np.interp(factor,[.926,1.024],[b,d])
        depth=1-flux/np.maximum(.2,baseline)
        profiles.append(depth)
        out[key+'_pEW']=float(np.trapezoid(depth[::-1],center*factor[::-1])) if hasattr(np,'trapezoid') else float(np.trapz(depth[::-1],center*factor[::-1]))
        out[key+'_depth']=float(depth.max())
        out[key+'_velocity']=vel[depth.argmax()]
    joint=np.minimum(profiles[0],profiles[1])
    out['joint_depth']=joint.max()
    out['joint_velocity']=vel[joint.argmax()]
    out['separation']=abs(out['alpha_velocity']-out['beta_velocity'])
    out['both']=min(out['alpha_pEW']/6562.8,out['beta_pEW']/4861.33)
    return out

def refs(exclude):
    events=[]; curves=[]
    with zipfile.ZipFile(OA/'tmp/templates.zip') as z:
        for file in sorted(z.namelist()):
            if not file.startswith('templates/') or not file.endswith('.lnw'):continue
            lines=z.read(file).decode('latin1').strip().splitlines()
            h=lines[0].split()
            name=h[5].lower()
            if not re.fullmatch(r'sn(19[0-9]{2}|20[01][0-9]|2020)[a-z]+',name) or name in exclude:continue
            typ=h[7]
            if typ=='IIb':fam='IIb'
            elif typ in ('Ib-norm','Ib-pec','Ic-norm','Ic-Broad'):fam='Ibc'
            elif typ.startswith('Ia-'):fam='Ia'
            elif typ.startswith('II'):fam='II'
            else:continue
            a=np.loadtxt(lines[-1024:])
            assert np.allclose(a[:,0],G,atol=.1)
            for ix,v in enumerate(a[USE,1:].T):
                if np.std(v)<.005 or np.mean(v==0)>.12 or not np.isfinite(v).all():continue
                events.append((name,typ,fam,ix))
                curves.append(v)
    frame=pd.DataFrame(events,columns=['ref','subtype','species','epoch'])
    assert not set(frame.ref)&exclude
    assert frame.groupby('ref').species.nunique().max()==1
    return frame,np.array(curves)
def transform(X,mask,width):
    a=gaussian_filter1d(X,width,axis=-1)-gaussian_filter1d(X,33,axis=-1)
    a[...,~mask]=0.
    return a/np.maximum(1e-12,np.linalg.norm(a,axis=-1,keepdims=True))

def match(frame,curves,signals,mask,width):
    X=transform(curves,mask,width)
    V=transform(signals,mask,width)
    # Up to about 1200 km/s. Do not wrap features across boundaries.
    shifts=np.lib.stride_tricks.sliding_window_view(np.pad(V,((0,0),(3,3))),V.shape[1],axis=1)
    sim=(shifts@X.T).max(axis=1)
    res=[]
    for scores in sim:
        a=frame.assign(sim=scores).sort_values('sim',ascending=False).drop_duplicates('ref')
        best=a.head(5)
        d=best.species.value_counts()
        b=a.groupby('species').head(3).groupby('species').sim.mean()
        pec=best.subtype.isin(['Ia-91bg','Ia-02cx','Ia-pec','Ia-02es','Ia-csm'])
        res.append(dict(IIb_margin=b.IIb-b.Ibc,Ia_margin=b.Ia-b.Ibc,II_margin=b.II-b.Ibc,
            top=best.iloc[0].subtype,nearest=best.iloc[0].ref,score=best.sim.iloc[0],vote=d.index[0],votes=d.iloc[0],pec_votes=int(pec.sum())))
    return pd.DataFrame(res)

def historical():
    # First acceptable epoch, independent of the outcome or match strength.
    rows=[]; signals=[]; exclude=set(); ledger=[]
    for path in sorted((HERE/'spectra').glob('*.json.gz')):
        d=json.loads(gzip.decompress(path.read_bytes()))
        name=d['name']
        exclude.add(name.lower())
        exclude.update(a['value'].lower() for a in d['alias'])
        types=[s['value'] for s in d['claimedtype']]
        typ=types[0] if types else ''
        label='IIb' if typ=='IIb' else 'Ibc' if typ.startswith(('Ib','Ic')) else 'Ia' if typ.startswith('Ia') else 'other'
        competing=any(t.startswith(('Ib','Ic')) for t in types) and 'IIb' in types
        item=dict(name=name,first_type=typ,all_types='|'.join(types),species=label,ambiguous=competing,
                  url=d['url'],sha=d['sha'],spectra=len(d['spectra']),status='no suitable optical spectrum')
        ledger.append(item)
        if not d['redshift']:continue
        z=float(d['redshift'][0]['value'])
        choices=[]
        for s in d['spectra']:
            if s.get('u_wavelengths')!='Angstrom' or s.get('u_time')!='MJD' or 'time' not in s:continue
            try:
                x,y=np.asarray([a[:2] for a in s['data']],float).T
                mjd=float(s['time'])
                flux=read_flux(x,y,z,bool(s.get('deredshifted',False)))
            except (ValueError,TypeError,IndexError):continue
            if flux is not None:choices.append((mjd,flux,s.get('filename','')))
        if not choices:continue
        mjd,(r,noise),file=min(choices,key=lambda v:v[0])
        item.update(status='used',z=z,time=mjd,file=file,noise=noise)
        rows.append(dict(item,sample='OSC'))
        signals.append(r)
    pd.DataFrame(ledger).to_csv(HERE/'spectral_ledger.csv',index=False)
    return rows,signals,exclude

def observed():
    meta=pd.read_csv(OA/'output/revision/archive.csv')
    p=pd.read_csv(ROOT/'extended/objects.csv',index_col='parent')
    rows=[];signals=[]
    for row in meta.itertuples():
        if row.band!='optical' or not pd.isna(row.duplicate_of) or row.parent not in p.index:continue
        z=p.at[row.parent,'catalog']
        dt=(pd.Timestamp(row.date)-pd.Timestamp('1858-11-17')).total_seconds()/86400-p.at[row.parent,'start']
        if not (-40<=dt<=90) or not np.isfinite(z) or row.separation_arcsec>=3:continue
        with zipfile.ZipFile(OA/'tmp/observed'/(row.parent+'.zip')) as f:raw=f.read(row.file)
        assert hashlib.sha256(raw).hexdigest()==row.sha256
        x,y=np.genfromtxt(io.BytesIO(raw),usecols=(0,1)).T
        data=read_flux(x,y,z)
        if data is None:continue
        r,noise=data
        rows.append(dict(sample='ZTF',name=row.parent,z=z,time=dt,file=row.file,noise=noise,sha=row.sha256))
        signals.append(r)
    return rows,signals

def evaluate(t):
    rows=[]
    for kind in ['IIb','Ia']:
        for sub,mask in [('all',t.species.isin(['Ibc',kind])),('omit_mixed',t.species.isin(['Ibc',kind])&~t.ambiguous.astype(bool))]:
            a=t[mask]
            y=a.species.eq(kind).to_numpy()
            rng=np.random.default_rng(169)
            ip=rng.choice(np.where(y)[0],(4000,y.sum()))
            iq=rng.choice(np.where(~y)[0],(4000,(~y).sum()))
            for key in ['alpha_pEW','beta_pEW','joint_depth','both','balmer_'+kind+'_margin','outside_'+kind+'_margin','full_'+kind+'_margin']:
                v=a[key].to_numpy()
                delta=v[ip][:,:,None]-v[iq][:,None,:]
                auc=((delta>0)+.5*(delta==0)).mean(axis=(1,2))
                lo,hi=np.quantile(auc,[.025,.975])
                rows.append(dict(kind=kind,subset=sub,signal=key,n_target=y.sum(),n_Ibc=(~y).sum(),auc=roc_auc_score(y,v),lo=lo,hi=hi))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/'spectral_metrics.csv',index=False)
    print(df[df.subset=='all'].round(3).to_string(index=False))

def measure(curves,ref,Y):
    records=[]
    for y in Y:
        a=line_data(y)
        rep=[line_data(y,z,s)['joint_depth'] for z in (-.002,0,.002) for s in (1.8,2.4,3.8)]
        records.append(dict(a,joint_min=min(rep),joint_max=max(rep)))
    d=pd.DataFrame(records)
    for name,mask,width in [('full',np.ones_like(W,bool),2.4),('outside',~BALMER,2.4),('balmer',BALMER,2.4),
                           ('narrow',np.ones_like(W,bool),1.8),('wide',np.ones_like(W,bool),3.8)]:
        d=pd.concat([d,match(ref,curves,Y,mask,width).add_prefix(name+'_')],axis=1)
    for family in ['IIb','Ia','Ibc','II']:
        d['consistent_'+family]=np.logical_and.reduce([d[t+'_vote'].eq(family)&d[t+'_votes'].ge(4)&d[t+'_score'].ge(.55) for t in ['full','narrow','wide']])
    return d

def run():
    r,s,exclude=historical()
    o,y=observed()
    exclude.update('sn'+row['name'] for row in o)
    frame,curves=refs(exclude)
    frame.to_csv(HERE/'template_names.csv',index=False)
    print('templates',len(curves),frame.ref.nunique(),'raw',len(r),len(o),flush=True)
    d=pd.DataFrame(r+o)
    scores=measure(curves,frame,np.array(s+y))
    out=pd.concat([d,scores],axis=1)
    out.to_csv(HERE/'per_spectrum.csv',index=False)
    t=out[out['sample']=='OSC']
    print(pd.crosstab(t.species,t.full_vote),flush=True)
    evaluate(t)
    print('ZTF',out[out['sample']=='ZTF'][['name','time','alpha_pEW','beta_pEW','joint_depth','full_vote','full_votes','full_score']].round(2).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()

