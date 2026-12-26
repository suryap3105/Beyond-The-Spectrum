"""Stress tests for dependence on phase, redshift and wavelength coverage."""
from hydrogen import *
def raw():
    t=pd.read_csv(HERE/'per_spectrum.csv')
    t=t[t['sample'].eq('OSC')&t.species.isin(['Ibc','IIb'])].set_index('name')
    selected=[]
    aliases=set()
    for path in sorted((HERE/'spectra').glob('*.json.gz')):
        d=json.loads(gzip.decompress(path.read_bytes()))
        name=d['name']
        aliases.add(name.lower())
        aliases.update(a['value'].lower() for a in d['alias'])
        if name not in t.index:continue
        rec=t.loc[name]
        choices=[]
        for s in d['spectra']:
            if s.get('u_wavelengths')!='Angstrom' or s.get('u_time')!='MJD' or 'time' not in s:continue
            try:
                time=float(s['time'])
                gap=time-rec.time
                if gap<-.000001 or gap>24:continue
                x,y=np.asarray([a[:2] for a in s['data']],float).T
                rest=bool(s.get('deredshifted',False))
                v=read_flux(x,y,rec.z,rest)
            except (TypeError,ValueError,IndexError):continue
            if v is not None:choices.append((gap,v[0],x,y,rest))
        e=min(choices,key=lambda a:a[0])
        assert abs(e[0])<.00001
        later=[a for a in choices if 7<=a[0]<=24]
        row=dict(name=name,species=rec.species,first=e[1])
        if later:
            a=min(later,key=lambda v:abs(v[0]-14))
            row.update(later=a[1],days=a[0])
        for tag,dz in [('low',-.002),('high',.002)]:
            v=read_flux(e[2],e[3],(1+rec.z)*(1+dz)-1,e[4])
            if v is not None:row[tag]=v[0]
        selected.append(row)
    return selected,aliases,t
def run():
    data,aliases,t=raw()
    f,X=refs(aliases)
    verified=pd.read_csv(HERE/'template_names.csv')
    assert f.equals(verified)
    output=[];margins=[]
    def compare(key,subset,mask,tag):
        y=np.array([r['species']=='IIb' for r in subset])
        a=match(f,X,np.array([r[key] for r in subset]),mask,2.4)
        scores=a.IIb_margin.to_numpy()
        names=[r['name'] for r in subset]
        if tag=='balmer' and key=='first':
            np.testing.assert_allclose(scores,t.loc[names,'balmer_IIb_margin'],atol=1e-8)
        output.append(dict(epochs=key,window=tag,n_IIb=y.sum(),n_Ibc=(~y).sum(),auc=roc_auc_score(y,scores)))
        margins.extend(dict(name=k,epochs=key,window=tag,margin=v) for k,v in zip(names,scores))
        print(output[-1],flush=True)
    print('usable',len(data),flush=True)
    for key in ['first','low','high']:
        compare(key,[r for r in data if key in r],BALMER,'balmer')
    for key in ['first','later']:
        compare(key,[r for r in data if 'later' in r],BALMER,'paired')
    # Shift both intervals together on the log wavelength grid. Controls can include other species.
    for bins in [-72,-54,-36,36,54,72]:
        mask=np.roll(BALMER,bins)
        compare('first',data,mask,'shift_'+str(bins))
    compare('first',data,BALMER&(W>5500),'alpha_region')
    compare('first',data,BALMER&(W<5500),'beta_region')
    pd.DataFrame(output).to_csv(HERE/'specificity.csv',index=False)
    pd.DataFrame(margins).to_csv(HERE/'margins.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()

