import d1 as d
import effects as e
from pathlib import Path
import json
import pandas as pd

for file in ('effects.py','run.py'):d.committed(Path(file))
out=Path('results')
assert not out.exists()
roster=d.guard()
print('Lock and identity checks passed')
q=d.frame(roster)
print('Membership matches original')
w,cols=d.get_features(q)
print('Cleared projection verified')
ex= e.main(w,cols)
tables={'power':d.power(),'counts':d.rollup(q),'effects':ex}
tabs=w[w.lost].groupby(['year','source','bin','label','sparse'],observed=True).size().reset_index(name='lost')
tabs['of_lost']=len(w[w.lost])
tabs[['lo','hi']]=[d.wil(n,len(w[w.lost])) for n in tabs.lost]
tables['lost_cross']=tabs
tables['boundary']=w[w.lost].sort_values(['year','gap','parent'])[['parent','year','source','label','n','sparse','K','best','worst','gap','bin','margin_shortfall']]
tables['contamination']=w[w.control].sort_values(['year','worst','parent'])[['parent','year','source','label','kind','n','sparse','K','best','worst']]
tables['sealed_design_rates']=pd.DataFrame([{'what':key,**d.rate(x,n)} for key,x,n in [
    ('prevalence_receipt',37,956),('registry_Ibc_supplied',28,37),('registry_controls_supplied',0,919),
    ('2021-23_reference',39,75),('2021-23_prevalence',107,2764),('linked_2024',833,1298),('linked_2025',10,1239),
    ('linked_all_later',843,2900),('direct_2024',832,1298),('alias_only_2024',1,1298),('linked_outer',843,5664)]])
assert len(ex)==600 and (ex.effect.dropna().abs()<=1).all()
assert len(tables['boundary'])==73 and tabs.lost.sum()==73
assert tables['power'].needed.tolist()==[10,14]*3
out.mkdir()
for name,x in tables.items():x.to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
d.audit['outputs']={f.name:d.sha(f) for f in sorted(out.glob('*.csv'))}
(out/'receipt.json').write_bytes((json.dumps(d.audit,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
print('D1 outputs only',list(d.audit['outputs']))
