"""Release only the matching parent/oid rows after verifying the committed queue lock."""
from confirmation.clear import *
def group(x):
    if x in ('SN Ib','SN Ic','SN Ic-BL','SN Ib/c'):return 1
    if x=='SN IIb':return 2
    if x.startswith('SN Ia') and x!='SN Ia' and '91T' not in x:return 3
    if x.startswith('SN Ia'):return 0
    if x.startswith('SN II'):return 4
    return -1
def main():
    register()
    verify(C/'lock');verify(C/'prefix')
    a=pd.read_parquet(C/'prefix/eligible.parquet')
    z=a.set_index('parent')
    assert z.index.is_unique and z.oid.is_unique
    pairs={str(k).encode()+b','+str(v).encode() for k,v in z.oid.items()}
    path=BASE/'ibc_comparison/direct/events.csv'
    with path.open('rb') as f:
        buf=io.BytesIO(f.readline()+b''.join(row for row in f if b','.join(row.split(b',',2)[:2]) in pairs))
    t=pd.read_csv(buf,usecols=['parent','oid','label','family','period','arm']).query('arm=="assisted"').set_index('parent')
    assert t.index.is_unique and set(t.index)<=set(z.index)
    t=t.reindex(z.index)
    assert (t.oid.isna()|t.oid.eq(z.oid)).all()
    t['kind']=t.label.fillna('').map(group)
    t['idx']=z.idx
    assert t.kind.eq(1).equals(t.family.eq('Ibc'))
    out=C/'outcomes';out.mkdir()
    write(out/'labels.csv',t.reset_index())
    seal(out,n=len(t),unknown=int(t.kind.lt(0).sum()),source='ibc_comparison/direct/events.csv',projected_sha256=sha(buf.getvalue()))
    print('Outcome ascertainment',len(t),int(t.kind.lt(0).sum()))
if __name__=='__main__':main()
