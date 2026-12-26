"""Supplementary provenance only, post-results. No label, score, modification or second queue."""
from confirmation.clear import *
from confirmation.release import fetch
from scipy.spatial import cKDTree
from catalogue import sphere,AS
def main():
    verify(C/'identity')
    a=pd.read_csv(C/'identity/eligible.csv',float_precision='round_trip')
    b=fetch('dataset_spec_pruned.csv','00167acfab4c77926e7e9334c0b1be3f')
    d=pd.read_csv(io.BytesIO(b),usecols=['NAME','RA','DEC'])
    assert d.NAME.nunique()==len(d)==6552
    assert d.RA.between(0,360).all() and d.DEC.between(-90,90).all()
    dist,_=cKDTree(sphere(d.RA,d.DEC)).query(sphere(a.ra,a.dec))
    deg=2*np.arcsin(dist/2)*AS
    m=a.oid.str.lower().isin(d.NAME.str.lower())
    save(C/'overlap.json',dict(confirmed_n=len(a),published_catalogue_n=len(d),older_id=int(a.oid.str[3:5].astype(int).lt(24).sum()),
        equal_ID=int(m.sum()),sky_1p5=int((deg<=1.5).sum()),sky_3=int((deg<=3).sum()),after_lock=True,changed_rows=0))
    print(read(C/'overlap.json'))
if __name__=='__main__':main()
