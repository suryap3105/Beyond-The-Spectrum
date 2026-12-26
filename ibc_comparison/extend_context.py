"""Last consistency tests use measured host colours and the independent redshift-free comparison."""
from extend_confirm import *

def host_evidence(s,x,host):
    # Cutoffs here are sensitivity tests, not inferred galaxy classifications.
    if host is None:host=pd.DataFrame(index=x['fixed'].index)
    h=host.reindex(index=x['fixed'].index,columns=['gr','ri','w23','rw'])
    a=x['fixed']
    base=s['fixed']
    prior=model('fixed')[2]
    delta=np.log(prior[0]/prior[-1])
    colours={'red':h.gr>.7,'red_ri':h.ri>.4,'both':(h.gr>.7)&(h.ri>.3),
             'ir':h.w23.lt(2.),'contrast':h.rw.gt(4.)}
    consistency={'distance':a['ia_closure_0.4']<2,
                'luminosity':a.ia_distance.abs()<.5,'shape':a.ia_fit_cost<.7,
                'shoulder':a.sed_shoulder>0,'colour':a.salt_colour.abs()<.3,
                'red_band':a.ia_secondary_residual<.5}
    f={}
    for name,mask in colours.items():
        for tag,test in consistency.items():
            f[name+'_'+tag]=mask&test&(base.Ia+delta>0)
        f[name+'_agreement']=mask&(base.Ia+delta>0)&(s['free'].Ia+delta>0)
    # Evaluate two physical checks together with a population-prior Ia warning.
    for name,condition in [('distance',consistency['distance']),('standard',consistency['luminosity'])]:
        for tag,test in consistency.items():
            if tag in ('distance','luminosity'):continue
            for origin in ['fixed','free','no_flux','no_ia','no_aug']:
                f['_'.join([name,tag,origin])]=condition&test&(s[origin].Ia+delta>0)
    return pd.DataFrame(f,index=a.index)

def initial(old,s,x):
    q=multi(old,s,x)
    line=(s['no_flux'].IIb>0)&(x['fixed'].sed_IIb_preference>0)&(x['fixed'].sed_line_contrast>0)
    knee=secondary(s,x)
    return q,knee,line

def check():
    d,r=read()
    s,x=prior_scores(d.index)
    q,k,l=initial(r,s,x)
    keep=q.queue_add_multi&~((k|l)&r.panel_queue)
    print('initial',decision(d,keep))
    host=pd.read_parquet(OLD/'host.parquet').loc[d.index]
    z=host_evidence(s,x,host)
    rows=[]
    for name,flag in z.items():
        rows.append(dict(arm=name,**decision(d,keep&~(flag&r.panel_queue))))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'host_checks.csv',index=False)
    z.to_parquet(OUT/'host_checks.parquet')
    print(df[df.retained.eq(65)&df.fp.lt(22)][['arm','tp','fp','retained','Ia','IIb','II_other']].to_string(index=False))
    print('host coverage',host.loc[keep&d.y.eq(0),['gr','ri','w23','rw']].groupby(d.species).count())
if __name__=='__main__':
    with threadpool_limits(limits=1):check()

