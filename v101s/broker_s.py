"""Out-of-source historical evaluation after predictions are locked. Not prospective qualification."""
from shared import *
from dust import calibrate
from experiment import M,score
from report_s import evaluate_frame
U=S/'additional'
def load_raw():
    entries=[];ids=[]
    for p in sorted(U.glob('*.csv.gz')):
        info=json.loads((U/p.name.replace('.csv.gz','.json')).read_text())
        assert B.sha(p)==info['sha256']
        a=pd.read_csv(p,float_precision='round_trip',dtype={'candid':str,'pid':str})
        assert set(a.oid)<=set(info['ids']) and a.mjd.lt(B.DATE).all()
        entries.append(a);ids.extend(info['ids'])
    return pd.concat(entries,ignore_index=True),ids
def prepare():
    C.verify(R/'design_seal.json');C.verify(R/'forecast_seal.json')
    meta=df(R/'outside_screen.csv').query("keep").copy()
    stored=df(R/'screen.csv.gz')
    prior=stored.loc[df(R/'review_queue.csv').query("reason=='prior_record'").index]
    assert not set(meta.index)&set(stored.index)
    a,ids=load_raw();xy=pd.concat([meta[['ra','dec']],prior[['ra','dec']]])
    assert sorted(xy.index)==sorted(ids)
    b=xy.reindex(a.oid)
    sep=np.hypot(((a.ra.values-b.ra.values+180)%360-180)*np.cos(np.deg2rad(b.dec.values)),a.dec.values-b.dec.values)*3600.
    use=(sep<=3)&a.fid.isin([1,2])&a.magpsf.between(0,40,inclusive='neither')&a.sigmapsf.gt(0)&a.rb.ge(.55)&a.isdiffpos.isin([-1,1])&~a.dubious.eq(True)
    a=a[use].sort_values(['oid','mjd','pid','candid']).drop_duplicates(['oid','fid','pid']).copy()
    delta=a.groupby(['oid','fid']).mjd.diff();a=a[delta.isna()|delta.gt(2/86400)].copy()
    a['band']=a.fid-1;flux=10**(.4*(27.5-a.magpsf))
    a['flux']=a.isdiffpos*flux;a['err']=.4*np.log(10)*a.sigmapsf*flux
    trigger=a[(a.flux/a.err)>=3].drop_duplicates('oid').set_index('oid')
    prior=prior[['parent','trigger','history_start','spec_obs','spec_record','bound']].copy()
    prior['earliest_clean_tap']=trigger.mjd
    prior['earlier_than_record']=prior.earliest_clean_tap<prior[['spec_record','bound']].min(axis=1)
    prior['receipt_verified']=False
    dump_frame(prior,'timing_followup.csv')
    t=trigger.mjd.reindex(a.oid).values
    a=a[(a.mjd.values>=t)&(a.mjd.values<=t+90)]
    curves={};rows=[]
    for oid,u in a[a.oid.isin(meta.index)].groupby('oid'):
        d=u[['mjd','band','flux','err']].to_numpy(float)
        curves[oid]=d
        rows.append(dict(object_id=oid,med_depth=u.diffmaglim.median(),**cols(d)))
    meta=meta.drop(columns=['unusable','complete_followup','early_record','evidence_after_trigger','reason','admitted']).join(pd.DataFrame(rows).set_index('object_id'))
    meta['trigger']=trigger.mjd;meta['first_packet']=trigger.candid;meta['diffmaglim']=trigger.diffmaglim
    meta['first_band']=trigger.fid;meta['reference']=trigger.rfid
    meta['mjd_receipt']=np.nan
    meta['MWEBV']=calibrate(meta)
    meta['year']=pd.to_datetime(meta.trigger,unit='D',origin='1858-11-17',errors='coerce').dt.year
    meta['reason']=np.select([meta.trigger.isna(),~meta.usable.eq(True),~meta.MWEBV.between(0,4),
        meta.trigger.gt(meta[['spec_record','bound']].min(axis=1)),~(meta.spec_obs-meta.trigger).between(0,180),meta.trigger.add(90).gt(B.DATE)],
        ['no_clean_trigger','insufficient','extinction','prior_record','spectrum_time','censored'],default='admitted')
    dump_frame(meta,'outside_admission.csv')
    q=meta[meta.reason.eq('admitted')].copy()
    q['quality']=q.quality.eq(True)
    assert q.parent.is_unique and q.index.is_unique and not q.veto.any() and not q.conflict.any()
    h=df(R/'parents.csv')
    assert not B.veto(q,h).any() and not B.veto(q,B.protected()).any()
    x=np.vstack([B.summarize(curves[i],e) for i,e in q.MWEBV.items()])
    np.savez_compressed(R/'outside_gr.npz',ids=q.index.to_numpy(str),gr=x)
    names=json.loads((M/'calibration.json').read_text())
    raw={}
    for name,par in names.items():
        cl=joblib.load(M/(name+'.joblib'))
        raw[name]=score(T.forecast(cl,x),np.array(par))
    np.savez_compressed(R/'outside_forecasts.npz',ids=q.index.to_numpy(str),**raw)
    C.lock(R/'outside_seal.json',[P/'broker_s.py',*U.glob('*'),R/'outside_gr.npz',R/'outside_forecasts.npz',R/'outside_admission.csv',
        R/'outside_evidence.csv.gz',R/'outside_screen.csv',R/'forecast_seal.json'])
    print('External group',meta.reason.value_counts().to_dict(),'earlier exposures',sum(prior.earlier_than_record))
    print(pd.crosstab(q.quality,q.truth),flush=True)
def run():
    if not (R/'outside_seal.json').exists():prepare()
    C.verify(R/'outside_seal.json')
    h=df(R/'outside_admission.csv').query("reason=='admitted'").copy()
    y=h.truth.map(B.codes).to_numpy(int);dense=h.quality.eq(True).values
    with np.load(R/'outside_forecasts.npz') as a:
        assert np.array_equal(h.index,a['ids'])
        p={k:a[k] for k in a.files if k!='ids'}
    z=evaluate_frame('outside',h,y,p,dict(combined=np.ones(len(y),bool),sparse=~dense,well=dense))
    print(z[z.key.isin(['uniform','full','balance'])][['group','key','enrolled','Ibc','TP','FP','AP','recall']].round(4).to_string(index=False))
if __name__=='__main__':run()
