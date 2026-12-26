"""Fail-closed input eligibility for research replay. Never opens a qualification stream."""
import numpy as np
import pandas as pd
def eligible_host(row,asof):
    """Require complete independent, ordered provenance. Unknown receipt always disables the host branch."""
    fields=['position_received','trigger','release_bound','catalogue_received','associated','z','ze','assoc_weight']
    if row.get('source') not in ('SDSS_photo','SDSS_spec','2MRS') or not isinstance(row.get('galaxy'),str) or not row.get('galaxy').strip():return False
    if row.get('accepted') is not True or row.get('discordant') is not False:return False
    try:p,t,r,c,a,z,e,w=map(float,[row.get(k) for k in fields])
    except (TypeError,ValueError):return False
    if not np.isfinite([p,t,r,c,a,z,e,w,asof]).all():return False
    return bool(r<t<=p<=a<=asof and r<=c<=a and .003<=z<=.30 and .0<e and .8<=w<=1.)
def eligible_visits(table,asof):
    """Refuse missing/late timestamps, unrecognized sources, labels and dates preceding exposure."""
    required={'object_id','source','mjd','receipt_mjd'}
    if not required.issubset(table) or set(table)&{'truth','subtype','label','redshift','type','label_available_mjd'}:
        raise ValueError('Incomplete or outcome-containing input')
    if not np.isfinite(asof):raise ValueError('Missing cutoff')
    t=pd.to_numeric(table.mjd,errors='coerce')
    u=pd.to_numeric(table.receipt_mjd,errors='coerce')
    return np.isfinite(t)&np.isfinite(u)&t.le(u)&u.le(asof)&table.source.isin(['detection','forced','limit'])&table.object_id.notna()
def exercise():
    good=dict(source='SDSS_spec',galaxy='fixture',accepted=True,discordant=False,position_received=60000.,trigger=60000.,
        release_bound=57967.,catalogue_received=57968.,associated=60000.1,z=.04,ze=.002,assoc_weight=.83)
    assert eligible_host(good,60001.)
    for field,val in [('associated',None),('associated',60002.),('source','unknown'),('source','transient'),
        ('release_bound',60000.01),('position_received',60002.),('catalogue_received',60001.),('assoc_weight',.70),
        ('accepted',False),('discordant',True),('ze',np.nan),('z',0.)]:
        assert not eligible_host({**good,field:val},60001.)
    frame=pd.DataFrame(dict(object_id=['fixture']*5,mjd=[60000.]*5,receipt_mjd=[60000.1,np.nan,59999.,60002.,60000.1],
        source=['limit','detection','forced','detection','unknown']))
    assert eligible_visits(frame,60001.).tolist()==[True,False,False,False,False]
    try:eligible_visits(frame.assign(truth='Ia'),60001.)
    except ValueError:pass
    else:raise AssertionError("Label guard failed")
if __name__=='__main__':exercise()
