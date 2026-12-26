"""Join reference evidence after the prediction file is locked. A science frame alone is not a class."""
from common_d import *
from html import unescape
def logs():
    out=[]
    for year in [2025,2026]:
        f=C/'sources/catalogues'/('updates'+str(year)[2:]+'.gz')
        t=unescape(re.sub('<[^>]*>','',gzip.decompress(f.read_bytes()).decode('latin1')))
        chunks=re.split(r'\b(202[56]/\d\d/\d\d)\b',re.sub(r'\s+',' ',t))
        for stamp_,text in zip(chunks[1::2],chunks[2::2]):
            if not stamp_.startswith(str(year)):continue
            for k,v in re.findall(r'\b(?:SN|AT)?(2025[a-z]+)\s*\(Type ([A-Za-z0-9/ -]+)\)',text):
                out.append([k,stamp_,norm('SN '+v.strip())])
    l=pd.DataFrame(out,columns=['parent','log_day','log_type']).drop_duplicates()
    l['end_mjd']=(pd.to_datetime(l.log_day,format='%Y/%m/%d',errors='coerce')-pd.Timestamp('1858-11-17')).dt.days+1
    return l.sort_values('end_mjd')
def run():
    check('enrollment');check('linkage');check('predictions')
    q=dload('disposition');names=set(q.parent)
    l=logs();l=l[l.parent.isin(names)];l.to_csv(R/'dated.csv',index=False)
    t={}
    for parent,r in registry():
        if parent not in names:continue
        a=r.get('d:type')
        if a and a not in ['nan','None','-']:t.setdefault(parent,set()).add(norm(a.strip()))
    gl=l.groupby('parent').log_type.agg(set).to_dict()
    q['registry']=q.parent.map(lambda u:'|'.join(sorted(t.get(u,set()))))
    q['dated']=q.parent.map(lambda u:'|'.join(sorted(gl.get(u,set()))))
    q['disputed']=q.parent.map(lambda u:len(t.get(u,set())|gl.get(u,set()))>1)
    q['bound']=q.parent.map(l.groupby('parent').end_mjd.min())
    q['truth']=q.registry.map(family);q['exact']=q.dated.eq(q.registry)&q.registry.ne('')&~q.disputed
    q['dated_ok']=q.exact&q.bound.le(END)&(q.bound-q.trigger).between(0,181)
    q['class_ok']=q.dated_ok&q.truth.isin(B.CL)
    q['case']=np.select([q.disputed,q.registry.eq(''),~q.truth.isin(B.CL),~q.exact,~q.dated_ok],
                    ['dispute','untyped','other_or_broad','no_matching_log','timing_unknown_or_late'],default='catalogue')
    a=dload('spectrum_ledger');s=a[a.status=='verified_frame'].copy()
    s['valid_time']=(s.observed-s.index.map(q.trigger)).between(0,180)
    s=s[s.valid_time]
    q['raw_count']=s.groupby(level=0).size().reindex(q.index,fill_value=0)
    q['raw_ids']=s.groupby(level=0).dp_id.agg('|'.join)
    q['first_spectrum']=s.groupby(level=0)['observed'].min()
    q['frame_backed']=q.class_ok&q.raw_count.gt(0)
    q['classification_receipt']=np.nan;q['V11_eligible']=False;q['training_allowed']=False
    q['source']=q.parent.map(lambda p:'https://www.wis-tns.org/object/'+p)
    q['date_source']='https://www.rochesterastronomy.org/sn2025/upd25.html'
    q.loc[~q.class_ok,'truth']=''
    save(q,'references')
    h=q.loc[dload('observations').index]
    print(pd.crosstab(h.status,h['case']).to_string(),flush=True)
    print(pd.crosstab(h.status,h.truth).to_string(),flush=True)
    print('Frame supported',pd.crosstab(h[h.frame_backed].status,h[h.frame_backed].truth).to_dict())
    print('Ibc',h[h.truth.eq('Ibc')].parent.tolist(),flush=True)
    print('Spectra candidates',h[h.raw_count>0].parent.tolist(),flush=True)
if __name__=='__main__':run()
