"""Build an offline exploratory post hoc object index from exported audit tables."""
from pathlib import Path
import csv,json
p=Path(__file__).resolve().parent
keys='iib_objects iib_against_selected review_ranked review_unrankable pairwise_unique exclusive_to_one missed_ibc ibc_parents registry_recall taxonomy'.split()
def rows(k):
    with (p/'tables'/(k+'.csv')).open(encoding='utf8',newline='') as f:
        a=list(csv.DictReader(f))
    for r in a:
        assert r.pop('evidence')=='Exploratory post hoc'
        for field,val in list(r.items()):
            if not val:del r[field]
            elif field not in {'group','period','year','parent','oid'}:
                try:r[field]=float(val)
                except ValueError:pass
    return a
js=json.dumps({k:rows(k) for k in keys},ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
(p/'Error_atlas.html').write_text((p/'atlas_template.html').read_text(encoding='utf8').replace('/*AUDIT_DATA*/{}',js),encoding='utf8',newline='\n')
