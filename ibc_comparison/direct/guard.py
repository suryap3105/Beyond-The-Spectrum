"""Retention and diagnostic policies. No identity-specific exceptions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
HERE=Path(__file__).resolve().parent

def require(frame,keys):
    if not frame.index.is_unique or frame[keys].isna().any().any():
        raise ValueError('One complete call per event is required')
    if not all(pd.api.types.is_bool_dtype(frame[k]) for k in keys):
        raise ValueError('Call columns must be boolean')

def protect(calls,panel):
    """Always keep calls from any of the three main versions. Also provide a wider alternative."""
    require(calls,['automatic','previous'])
    require(panel,['automatic_panel','automatic_panel_recovery'])
    if not calls.index.equals(panel.index):raise ValueError('Unaligned calls')
    x=calls[['automatic','previous']].copy()
    x['panel']=panel.automatic_panel
    x['panel_recovery']=panel.automatic_panel_recovery
    x['two_versions']=x.previous|x.automatic
    x['protected']=x.two_versions|x.panel
    x['wide']=x.protected|x.panel_recovery
    x['restored']=x.protected&~x.automatic
    return x

def risks(rival,s):
    if not rival.index.equals(s.index):raise ValueError('Unaligned rival features')
    a=s[['pec','Iax','bg','other_pec','IIb']].copy()
    for name in ['Ia','II','IIb']:
        a['rival_'+name]=expit(rival[name])
    if not np.isfinite(a).all().all():raise ValueError('Invalid risk values')
    return a

def calibrate(calls,risk,truth):
    """An experimental control. Fit on development only. The maxima are not guarantees."""
    if not calls.index.equals(risk.index) or not truth.index.equals(risk.index):raise ValueError('Alignment')
    result={}
    for tag,mask in [('all',calls.wide),('restore',calls.wide&~calls.automatic)]:
        scores=risk[mask&truth]
        if not len(scores):raise ValueError('No calibration examples')
        result[tag]=dict(n=len(scores),limits=scores.max().to_dict())
    return result

def apply(calls,panel,s,rival,calibration):
    """The protected output is independent of all warnings. Keep experimental decisions separate."""
    out=protect(calls,panel)
    scores=risks(rival,s)
    if not out.index.equals(scores.index):raise ValueError('Alignment')
    for tag in ['all','restore']:
        cap=pd.Series(calibration[tag]['limits'])
        if set(cap.index)!=set(scores.columns):raise ValueError('Invalid calibration')
        out[tag+'_alert']=scores.gt(cap+1.e-10,axis=1).any(axis=1)
    out['rare_alert']=s[['Iax_alert','bg_alert','other_pec_alert','pec_alert']].any(axis=1)
    out['rare_ii_alert']=out.rare_alert|s.IIb_alert
    out['triage']=out.protected&(out.rare_ii_alert|out.all_alert|out.restored)
    out['test_veto']=out.protected&~out.rare_ii_alert
    out['test_caps']=out.protected&~out.all_alert
    out['test_restore']=out.automatic|(out.protected&~out.restore_alert)
    out['test_wide_restore']=out.automatic|(out.wide&~out.restore_alert)
    out['test_combined']=out.test_restore&~out.all_alert
    return out

