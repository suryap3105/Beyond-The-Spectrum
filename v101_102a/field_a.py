"""Attach field IDs from historical reference exposures. Verify alternate names against earlier ledgers."""
from features_a import *
def main(live=False):
    a=new_data()
    # Only use references tied to recorded, pre-cutoff public detection identifiers.
    ids=sorted(a.index);d=incoming(False)['detection'];d=d[d.oid.isin(ids)]
    q="SELECT oid,rfid,candid,fid,field FROM ztf.reference WHERE oid IN ("+','.join("'"+k+"'" for k in ids)+") AND candid IN ("+','.join(d.loc[(d.mjd-d.oid.map(a.trigger)).abs()<1.e-6,'candid'].astype(str))+")"
    assert set(d.oid)==set(ids) and all(k.isdigit() for k in d.candid)
    t=csv(q,'fields',live)
    assert set(t.oid)<=set(ids)
    trigger=d[(d.mjd-d.oid.map(a.trigger)).abs()<1.e-6]
    ref=trigger.merge(t,on=['oid','candid','fid','rfid'])
    # A discovery exposure can refer to a reference first linked through a different, earlier alert.
    q2="SELECT DISTINCT r.oid, r.rfid, r.fid, r.field FROM ztf.reference AS r JOIN ztf.detection AS d ON (r.oid=d.oid AND r.candid=d.candid) WHERE d.mjd < 60675 AND r.oid IN ("+','.join("'"+k+"'" for k in ids)+")"
    extra=csv(q2,'field_links',live)
    assert set(extra.oid)<=set(ids)
    ref=pd.concat([ref,trigger.merge(extra,on=['oid','fid','rfid'])])
    counts=ref.groupby('oid').field.nunique()
    a['field']=ref.groupby('oid').field.first().where(counts.eq(1))
    idt=df(B.V/'inputs/identity_records.csv.gz')
    prior=set()
    for row in idt.itertuples():prior.update(B.aliases(row.object_id,row.parent,row.aliases))
    for frame in [df(A/'screen.csv.gz'),df(A/'outside_screen.csv')]:
        for v in frame.alias_list.dropna():prior.update(B.aliases(re.sub(r'\s{2,}','|',v)))
    alias=[sorted(B.aliases(oid,x.parent,re.sub(r'\s{2,}','|',str(x.alias_list)))&prior) for oid,x in a.iterrows()]
    a['alias_overlap']=['|'.join(x) for x in alias]
    a['master_match']=B.veto(a,idt)
    a['training_allowed']=a.alias_overlap.eq('')&~a.master_match
    print('Fields',sum(a.field.notna()),'unresolved alternate name overlap',sum(~a.training_allowed),flush=True)
    a[['field','alias_overlap','master_match','training_allowed']].to_csv(R/'fields.csv')
if __name__=='__main__':main('live' in sys.argv)
