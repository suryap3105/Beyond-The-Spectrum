from evidence.common import *
from erfa import cal2jd

def bounds(spec,peak,z,dt=0):
    need(min(z)>-1 and dt>=0,'invalid phase input')
    vals=[(spec+delta-t)/(1+r) for delta in (-dt,dt) for r in z for t in peak]
    return round(min(vals),4),round(max(vals),4)

def reconstruct(out,fits):
    cfg=config('phase_config')
    summary=[]
    for s in rows(V/'spectroscopy/quality/acquired.csv'):
        name=parent(s['object'])
        if name not in {r['parent_id'] for r in fits}: continue
        # Pure Gregorian calendar difference only. Do not silently assign a time scale.
        from datetime import datetime
        stamp=datetime.fromisoformat(s['date_UT'])
        spec=cal2jd(stamp.year,stamp.month,stamp.day)[1]+(stamp.hour*3600+stamp.minute*60+stamp.second+stamp.microsecond/1e6)/86400
        for band in ['c','o']:
            group=[r for r in fits if r['parent_id']==name and r['band']==band and r['status']=='EXPLORATORY']
            methods={r['model_name'] for r in group}
            z=float(s['z'])
            peak=[x for r in group for x in (r['lo'],r['hi'])]
            supported=len(methods)>=2
            interval=bounds(spec,peak,[z-cfg['z_stress'],z+cfg['z_stress']],cfg['time_stress_days']) if supported else ('','')
            summary.append(dict(parent_id=name,instrument=s['instrument'],spectrum=s['tns_id'],time_UT=s['date_UT'],
                band=band,methods='|'.join(sorted(methods)),peak_min=min(peak) if supported else None,
                peak_max=max(peak) if supported else None,z=z,rest_min=interval[0],rest_max=interval[1],
                confidence='EXPLORATORY' if supported else 'INSUFFICIENT_DATA',
                time_status='UNKNOWN',phase_eligibility='WITHHELD',reason='clock, shared errors and sampling unverified'))
    need(len(summary)==8,'spectral timing coverage')
    table(out/'phase/intervals.csv',summary)
    return summary
