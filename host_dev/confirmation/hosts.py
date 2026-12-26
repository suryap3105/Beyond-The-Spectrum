"""Same coordinate-only PS1 association as the approved H0b, same dated SDSS and 2MRS conflicts."""
from confirmation.clear import *
import fetch, catalogue, b_match,photo_screen
def roster():
    verify(C/'prefix')
    frame=pd.read_csv(C/'prefix/coordinates.csv',float_precision='round_trip')
    assert frame.idx.tolist()==list(range(len(frame))) and list(frame)==['idx','ra','dec']
    return list(fetch.csv.DictReader(io.StringIO((C/'prefix/coordinates.csv').read_text())))
def prep():
    for n in ('fetch.py','schema.py','b_match.py','match.py','photo_screen.py','catalogue.py','H0_CONFIG.json','H0B.sql'):tracked(D/n,'ceb2e10b')
    fetch.roster=roster
    fetch.CACHE=D/'cache'/'confirmation_sdss'
def process(raw_sha,n):
    # Apply only the existing assignment and feature calculations. No H0b development checks run on later rows.
    prep()
    a=pd.read_parquet(C/'prefix/eligible.parquet')
    a['stage']='evaluation'
    a['SDSS_DR14_release']='2017-07-31'
    a['PS1_DR1_release']='2016-12-19'
    a['TwoMRS_release']='2017-09-19'
    a['PS1_STRM_release']='2020-10-08'
    assert a.trigger_utc.gt('2020-10-08').all()
    sd,field,requests=catalogue.sdss(a)
    cfg=read(D/'H0_CONFIG.json')
    text=(D/'b_match.py').read_text()
    body=text[text.index('    v=pd.read_csv'):text.index('    allowed(a)')]
    body=body.replace('int(sys.argv[2])','rowcount').replace("pd.read_parquet(D/'cones/galaxies.parquet')","observations")
    part=(D/'photo_screen.py').read_text()
    date=part[part.index('def dated'):part.index('def match')]
    date=date.replace("    verify(D/'cones')","").replace("pd.read_parquet(D/'cones/galaxies.parquet')","observations")
    derive=part[part.index('    host=g.reindex'):part.index("    out=D/'leak'")]
    env={**vars(b_match),**vars(photo_screen),'config':cfg,'par':cfg['distance'],'rowcount':n,'observations':sd,'raw':pinned(D/'cache/confirmation_strm.csv',raw_sha)}
    exec(date+'\ndef assign(a):\n'+body+'    g=dated(a,g)\n'+derive+'    return f,a,v,g\n',env)
    f,a,v,g=env['assign'](a)
    for key in ['status','SDSS_DR14_release','TwoMRS_release','PS1_DR1_release','PS1_STRM_release','trigger_utc','ps1_overlap','field_supported','east','west']:f[key]=a[key]
    assert f.timely.all() and not f.ps1_overlap.any() and (f.spec_mjd.dropna()<np.floor(a.start[f.spec_mjd.notna()])).all()
    out=C/'hosts';out.mkdir()
    f.to_parquet(out/'features.parquet',index=False)
    v.to_parquet(out/'cones.parquet',index=False)
    g.to_parquet(out/'galaxies.parquet',index=False)
    sd.to_parquet(out/'sdss.parquet',index=False)
    write(out/'source_audit.csv',requests)
    seal(out,raw_sha=raw_sha,n=n,assigned=int(f.associated.sum()),methods=f.method.value_counts().to_dict())
    print('locked host inputs',len(a),int(f.associated.sum()),f.method.value_counts().to_dict())
if __name__=='__main__':
    if sys.argv[1]=='sdss':
        prep()
        fetch.main()
    else:process(sys.argv[1],int(sys.argv[2]))
