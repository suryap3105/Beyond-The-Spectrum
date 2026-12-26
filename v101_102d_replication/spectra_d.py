"""Public science-frame linkage by exact designation and targeted position. No outcome join."""
from frames_d import *
from scipy.spatial import cKDTree
def sky(a):
    r=np.deg2rad(a.ra);d=np.deg2rad(a.dec)
    return np.column_stack([np.cos(r)*np.cos(d),np.sin(r)*np.cos(d),np.sin(d)])
def join(live):
    q=df(R/'requests.csv')
    u=df(C/'results/recovery.csv');u['discovery']=u.trigger
    z=pd.concat([q,u],sort=False);assert z.index.is_unique and z.parent.is_unique
    keys={k.lower():k for k in z.index};keys.update({p:k for k,p in z.parent.items()})
    pt=cKDTree(sky(z))
    obs=pd.concat([pd.read_csv(f,low_memory=False) for f in sorted((S/'eso').glob('obs*.gz'))],ignore_index=True)
    obs=obs.dropna(subset=['ra','dec'])
    assert obs.dp_id.is_unique
    d,idx=pt.query(sky(obs))
    rows=[];checks=[]
    for t,dist,j in zip(obs.itertuples(),d*206264.806,idx):
        line=' '.join(map(str,[t.object,t.target,t.ob_name])).lower()
        names=set(re.findall(r'(?:20[12]\d[a-z]+|ztf[12][0-9][a-z]{7})(?![a-z0-9])',line))
        exact={keys[n] for n in names if n in keys}
        if not exact and dist>3:continue
        oid=z.index[j];v=z.loc[oid]
        when=t.mjd_obs-v.discovery
        state='position_only'
        if exact:
            if exact!={oid} or dist>60:state='ambiguous'
            elif not -30<=when<=210:state='date_review'
            elif pd.to_datetime(t.release_date,utc=True)>=pd.Timestamp('2026-12-17',tz='UTC'):state='unreleased'
            else:state='acquire'
        r=dict(object_id=oid,parent=v.parent,dp_id=t.dp_id,instrument=t.instrument,discovery=v.discovery,sep=dist,exact=bool(exact),name=t.object,observed=t.mjd_obs,exposure=t.exposure,release=t.release_date,status=state,source=t.access_url,prior=oid in u.index)
        if state=='acquire':
            try:
                a=get(t,live);checks.append(dict(object_id=oid,parent=v.parent,**a));r['status']='verified_frame'
            except (requests.RequestException,ValueError,OSError,AssertionError,StopIteration,fits.verify.VerifyError) as error:
                print('Review',t.dp_id,str(error)[:96],flush=True);r['status']='fetch_review'
        rows.append(r)
    out=pd.DataFrame(rows)
    print(out.groupby(['prior','status']).agg(frames=('dp_id','size'),parents=('object_id','nunique')),flush=True)
    out.to_csv(R/'spectrum_ledger.csv',index=False)
    pd.DataFrame(checks).to_csv(R/'frame_checks.csv',index=False)
    prod=pd.read_csv(S/'eso/reduced.gz',low_memory=False).rename(columns={'s_ra':'ra','s_dec':'dec'}).dropna(subset=['ra','dec'])
    ds,js=pt.query(sky(prod));prod['object_id']=z.index[js];prod['offset']=ds*206264.806
    prod=prod[prod.offset<=3];prod.to_csv(R/'reduced_candidates.csv',index=False)
    print('Reduced positional candidates',len(prod),flush=True)
if __name__=='__main__':join('live' in sys.argv)
