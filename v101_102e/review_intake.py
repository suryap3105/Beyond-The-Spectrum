"""Read only a blinded review packet. Validate returned evidence without promoting it to training truth."""
from fetch_e import *
from urllib.parse import urlparse
def validate(path):
    allowed=pd.read_csv(R/'review_packet.csv',index_col=0,keep_default_na=False)
    x=pd.read_csv(path,index_col=0,keep_default_na=False,dtype=str)
    if not x.index.is_unique or set(x.columns)!=set(allowed.columns) or not len(x) or not set(x.index)<=set(allowed.index):
        raise ValueError('Unexpected review schema or identity')
    for k,v in x.iterrows():
        t=allowed.loc[k]
        if any(str(t[f])!=v[f] for f in ['parent','alias_list']) or not np.allclose(t[['ra','dec','trigger']].astype(float),v[['ra','dec','trigger']].astype(float),rtol=0,atol=1e-8):
            raise ValueError('Identity changed')
        if v.decision in ('','pending','hold','conflict','outside'):continue
        if v.decision!='supported':raise ValueError('Unknown review status')
        for f in ['identity_evidence','instrument','spectrum_utc','report_utc','original_subtype','subtype','revision','reviewer','classification_position']:
            if not v[f].strip():raise ValueError('Missing '+f)
        if v.reviewer.strip().lower() in ['codex','pending','unknown','none']:raise ValueError('Missing external review')
        if not v.report_id.strip() and not v.spectrum_id.strip():raise ValueError('Missing reference identifier')
        if v.original_subtype!=v.subtype and (not v.second_reviewer.strip() or v.second_reviewer.strip().lower()==v.reviewer.strip().lower()):
            raise ValueError('Subtype change requires independent resolution')
        url=urlparse(v.source_url)
        if url.scheme!='https' or not url.hostname:raise ValueError('Missing reference')
        ra,dec=map(float,v.classification_position.split())
        if not 0<=ra<360 or not -90<=dec<=90 or np.hypot(((ra-t.ra+180)%360-180)*np.cos(np.radians(t.dec)),dec-t.dec)*3600>3:
            raise ValueError('Position mismatch')
        def mjd(z):
            a=pd.Timestamp(z)
            if a.tz is None:raise ValueError('UTC offset missing')
            return a.tz_convert('UTC').to_julian_date()-2400000.5
        obs=mjd(v.spectrum_utc);report=mjd(v.report_utc)
        if not t.trigger<=obs<=report or obs-t.trigger>180 or report-t.trigger>181 or report>=61040:raise ValueError('Date outside D')
        if v.class_receipt_utc and not mjd(v.class_receipt_utc)>=report:raise ValueError('Receipt precedes report')
    return x.decision.value_counts(dropna=False).to_dict()
if __name__=='__main__':print('Format checks only. Source and reviewer identity require separate verification.',validate(Path(sys.argv[1])))
