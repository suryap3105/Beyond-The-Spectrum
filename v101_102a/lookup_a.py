"""Crossmatch the position-screened catalogue without passing classification labels to the broker."""
from fetch_a import *
def candidates():
    return pd.read_csv(R/'candidate_screen.csv',index_col=0,float_precision='round_trip').query("reason=='search'").sort_index()
def cones(args):
    frame,i,live=args
    form="1=CONTAINS(POINT('ICRS',meanra,meandec),CIRCLE('ICRS',{:.8f},{:.8f},0.000834))"
    q="SELECT oid,meanra,meandec,firstmjd FROM ztf.object WHERE firstmjd < 60675 AND ("+' OR '.join(form.format(r.ra,r.dec) for r in frame.itertuples())+")"
    return csv(q,f'cone_{i:04}',live)
def lookup(live=False):
    h=candidates()
    todo=[(h.iloc[i:i+24],i,live) for i in range(0,len(h),24)]
    a=[cones(todo[0])]
    print('First lookup',len(a[0]),flush=True)
    with ThreadPoolExecutor(2) as w:
        for t in w.map(cones,todo[1:]):a.append(t)
    x=pd.concat([t for t in a if len(t)],ignore_index=True).drop_duplicates()
    assert len(x) and x.firstmjd.lt(60675).all()
    return x
if __name__=='__main__':
    x=lookup('live' in sys.argv)
    print('Unique historical counterparts',x.oid.nunique())
