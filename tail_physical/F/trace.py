"""Trace already-flagged, lock-disjoint development components only."""
from identities import *
from scipy.spatial.distance import pdist

BASE='32a3aa6806f7198844e23d3341a868ac61f673e0'
def main():
    cfg,p,old,spec=require()
    for name in ['TRACE.md','artifacts/identity_check.json','artifacts/identity_sources.csv','artifacts/training_clearance.csv']:
        assert git('show',BASE+':F/'+name)==(HERE/name).read_bytes()
    archive=json.loads((OUT/'identity_check.json').read_bytes())
    assert hashes(archive['outputs'])==archive['outputs']
    assert archive['programs']['identities.py']==sha((HERE/'identities.py').read_bytes())
    f=pd.read_csv(OUT/'training_clearance.csv').set_index('manifest_row')
    bad=f[~f.eligible]
    assert not bad.filter(regex='^g7_').any().any()
    a=roles()
    tr=a[a.role.isin(p['population']['training_roles'])]
    catalog=pd.read_csv(OUT/'identity_sources.csv')
    g=Graph()
    for source in catalog.itertuples():
        if source.path=='oanet_0.8/data/processed/bts.parquet':
            df=projected(source.path,pq.ParquetFile(ROOT/source.path,pre_buffer=False).read(
                columns=cfg['identity']['bts_fields']).to_pandas().fillna(''))
        else:df=project_csv(source.path)
        assert sources[-1]['sha256']==source.sha256
        g.ingest(source.path,df)
    for frame in [tr,a[a.role.eq('calibration')&a.survey.eq('ZTF')],a[a.block.eq('2021-23')]]:
        g.ingest('manifest',frame[['parent','oid']].fillna(''))
    g.grouped()
    output=[]
    for idx,r in bad.iterrows():
        parent=tidy(tr.loc[idx,'parent'])
        root=g.get(parent)
        keys=g.ident[root]
        points=g.xy[root]
        assert len(points)==r.position_count and len(keys-row_keys(tr.loc[idx]))==r.other_keys
        separation=float(np.degrees(2*np.arcsin(pdist(vector(sorted(points))).max()/2))*3600)
        for name in sorted(keys):
            output.append(dict(row=idx,parent=parent,role=r.role,token=name,
                iau=bool(tns.fullmatch(name)),maximum_separation_arcsec=round(separation,6),
                sources='|'.join(sorted(k for k,table in g.byfile.items() if name in table))))
    df=pd.DataFrame(output)
    save('ambiguities.csv',df)
    write('trace_receipt.json',dict(**code(),clearance_commit=BASE,outputs=hashes(['ambiguities.csv'])))
    print(df[df.iau].to_string(index=False))
if __name__=='__main__':main()
