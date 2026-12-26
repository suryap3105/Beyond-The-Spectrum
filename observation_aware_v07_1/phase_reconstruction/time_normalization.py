import astropy
from astropy.time import Time

def normalize(value,fmt,scale,convention,location=None):
    record=dict(time_value=value,time_format=fmt,time_scale=scale or 'UNKNOWN',location=location,
                clock_source=convention,conversion='NONE',conversion_version='astropy '+astropy.__version__,
                time_status='UNKNOWN',mjd_same_scale=None,phase_eligibility='WITHHELD')
    if value and fmt.lower() in ('jd','mjd') and scale.lower() in ('tai','tt','utc','tdb','tcb','tcg') and convention:
        t=Time(float(value),format=fmt.lower(),scale=scale.lower())
        record.update(time_status='PASS',mjd_same_scale=t.mjd,conversion='same-scale MJD')
    return record
