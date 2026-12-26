"""Evidence audit only. Classifier code never imports this module."""
import json
import numpy as np
import pandas as pd
from cohorts import RESULT,ROOT,WISE,QUEUE,DEV,POS,family,sphere

def separation(ra,dec,r,d):
    x=sphere([ra,r],[dec,d])
    return np.rad2deg(2*np.arcsin(np.minimum(1,np.linalg.norm(x[0]-x[1])/2)))*3600

def index():
    w=pd.read_csv(WISE,skipinitialspace=True,low_memory=False)
    w=w[(w.Public=='Y')&(w['Spec. type']=='Object')].copy()
    w['parent']=w['IAU name'].str.replace(r'^(SN|AT) +','',regex=True).str.strip().str.lower()
    return {k:g for k,g in w.groupby('parent')}

def assess(row,w,meta):
    parent=row.parent
    entry=w.get(parent)
    ids=[]; labels=set()
    if entry is not None:
        for _,s in entry.iterrows():
            dist=separation(row.ra,row.dec,float(s['Obj. RA']),float(s['Obj. DEC']))
            if dist<=3:
                labels.add(s['Obj. Type'].strip())
                if s['Obj. Type'].strip()==row.label:
                    ids.append(str(s['Spec. ID']))
    m=meta.get(parent,{})
    reports=m.get('reports',[])
    spec=m.get('spectra',[])
    ws=m.get('wise_spectra',[])
    pos=[]
    for key in ['','w']:
        if m.get(key+'ra') is not None:
            pos.append(separation(row.ra,row.dec,m[key+'ra'],m[key+'dec']))
    ok=bool(pos and max(pos)<=3)
    group_types={r[3] for r in reports}
    page_types=set(m.get('type',[]))|{m.get('wtype','')}
    page_types.discard('')
    observed=group_types|page_types|labels
    inc={family(t) for t in observed}
    inc.discard('exclude')
    expected=row.family
    mismatch=bool(inc- {expected})
    cross=any((f=='Ibc')!=(expected=='Ibc') for f in inc)
    # A different group name is necessary but insufficient for independence.
    groups={r[2] for r in reports if r[2] not in ('','None','--') and family(r[3])==expected}
    instruments={s[2] for s in spec if s[2] not in ('','Other / Other')}
    dual=ok and len(groups)>=2 and len(instruments)>=2 and not mismatch
    note=('boundary conflict' if cross else 'other family conflict' if mismatch else
          'position mismatch' if pos and not ok else 'multiple groups and instruments' if dual else
          'matched public report' if ok and row.label in group_types else
          'archive label only' if ids or (ok and row.label in page_types) else
          'insufficient evidence')
    return dict(survey=row.survey,parent=parent,label=row.label,family=expected,status=row.status,
            index_match=bool(ids),index_ids='|'.join(sorted(ids)),index_types='|'.join(sorted(labels)),
            targeted=bool(m),max_offset_arcsec=max(pos) if pos else np.nan,position_ok=ok,
            TNS=m.get('tns',''),certificate=m.get('certificate',''),WISeREP=m.get('wise',''),
            web_types='|'.join(sorted(page_types)),report_types='|'.join(sorted(group_types)),
            reports=len(reports),named_matching_groups=len(groups),TNS_instruments=len(instruments),
            TNS_spectra=len(spec),WISeREP_spectra=len(ws),exact_report=ok and row.label in group_types,
            multi_group_evidence=dual,cross_boundary=cross,family_conflict=mismatch,assessment=note,
            independent_adjudication='UNVERIFIED')

def main():
    web=[json.loads(t) for t in (ROOT/'data/public_metadata.jsonl').read_text(encoding='utf-8').splitlines() if t]
    meta={z['parent']:z for z in web}
    def degrees(value):
        h,m,s=map(float,value.split(':'))
        return (-1 if value.startswith('-') else 1)*(abs(h)+m/60+s/3600)
    for r in pd.read_csv(ROOT/'data/tns_listings.csv').itertuples():
        obj=meta[r.parent]
        assert obj['ra'] is None and not obj['type']
        obj.update(ra=15*degrees(r.ra_hms),dec=degrees(r.dec_dms),type=[r.type],tns=r.url)
    for r in pd.read_csv(ROOT/'data/additional_positions.csv',keep_default_na=False).itertuples():
        obj=meta[r.parent]
        assert obj['ra'] is None and obj['wra'] is None
        if r.source=='WISeREP':
            assert r.url==obj['wise']
            obj.update(wra=15*degrees(r.ra_hms),wdec=degrees(r.dec_dms),wtype=r.type)
        else:
            obj.update(ra=15*degrees(r.ra_hms),dec=degrees(r.dec_dms),type=[r.type],tns=r.url)
    w=index()
    p=pd.read_csv(RESULT/'parents.csv')
    original=pd.read_parquet(DEV).drop_duplicates('parent').rename(columns={'type':'label','ra_deg':'ra','dec_deg':'dec'})
    old=pd.read_csv(QUEUE)[['parent','oid']].merge(original,validate='1:1',on=['parent','oid'])
    old['status']='historical'
    old['survey']='ZTF_R3'
    atlas=p.query("survey=='ATLAS' and status=='later' and family=='Ibc'")
    assert len(old)==66 and len(atlas)==74 and len(web)==len(meta)
    assert set(meta)==set(old.parent)|set(atlas.parent)
    for m in web:
        assert all(k.startswith('https://www.wis-tns.org/') or k.startswith('https://www.wiserep.org/')
                   for k in [m['tns'],m['certificate'],m['wise']] if k)
        assert len({q[0] for q in m['reports']})==len(m['reports'])
    evidence=pd.DataFrame([assess(r,w,meta) for r in p.itertuples()])
    evidence.to_csv(RESULT/'evidence.csv',index=False)
    r3=pd.DataFrame([assess(r,w,meta) for r in old.itertuples()])
    all_targets=pd.concat([r3,evidence[evidence.parent.isin(atlas.parent)]])
    all_targets.to_csv(RESULT/'targeted_audit.csv',index=False)
    items=[]
    for n,m in meta.items():
        for kind,rows in [('report',m['reports']),('TNS_spectrum',m['spectra']),('WISeREP_spectrum',m['wise_spectra'])]:
            for rec in rows:
                link=(m['tns'] or m['certificate']) if kind!='WISeREP_spectrum' else m['wise']
                items.append(dict(parent=n,kind=kind,record_id=rec[0],utc=rec[1],
                         instrument_or_group=rec[2],reported_type=rec[3] if kind=='report' else '',url=link))
    pd.DataFrame(items).to_csv(RESULT/'records.csv',index=False)
    summary=[]
    for name,g in all_targets.groupby('survey'):
        summary.append(dict(sample=name,n=len(g),position_ok=g.position_ok.sum(),exact_report=g.exact_report.sum(),
              linked_spectrum=((g.TNS_spectra+g.WISeREP_spectra>0)|g.index_match).sum(),
              multiple=g.multi_group_evidence.sum(),cross_boundary=g.cross_boundary.sum(),
              family_conflict=g.family_conflict.sum(),adjudicated=0))
    pd.DataFrame(summary).to_csv(RESULT/'labels.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print(all_targets[all_targets.family_conflict|all_targets.multi_group_evidence|
              (all_targets.max_offset_arcsec>3)][['survey','parent','label','web_types','index_types','report_types','assessment']].to_string(index=False))
    print(evidence[evidence.status=='later'].groupby(['survey','family']).index_match.agg(['size','sum']))

if __name__=='__main__':
    main()
