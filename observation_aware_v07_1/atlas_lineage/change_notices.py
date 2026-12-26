import math
from astropy.time import Time
NOTICE='2026-12-17T19:45:00'
BOUNDARY=float(Time(NOTICE,format='isot',scale='utc').mjd)
def regime(t):
    if t is None or not math.isfinite(t):
        return 'UNKNOWN'
    return 'AFTER_NOTICE' if t>=BOUNDARY else 'BEFORE_NOTICE'

def group_key(r):
    return r['parent_id'],r['filter'],math.floor(r['mjd']),r['template_regime']
