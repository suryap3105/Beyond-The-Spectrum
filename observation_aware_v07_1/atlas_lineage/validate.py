import math
def evaluate_diagnostic_quality(r,cfg):
    try:
        f,e,c,err=[float(r[k]) for k in ('uJy','duJy','chi/N','err')]
        bad=[]
        if not math.isfinite(f): bad.append('flux')
        if not 0<e<=cfg['max_duJy']: bad.append('error')
        if not cfg['chi_min']<=c<=cfg['chi_max']: bad.append('chi')
        if err!=cfg['native_err']: bad.append('tphot')
        if r['F'] not in cfg['bands']: bad.append('band')
        if r['Obs'].strip().lower() in cfg['unresolved']: bad.append('unresolved_image')
        if r['multiplicity']!=1: bad.append('repeated_obs')
        return ('FAIL' if bad else 'PASS'),bad
    except (ValueError,KeyError,TypeError):
        return 'UNKNOWN',['missing_or_invalid_field']
