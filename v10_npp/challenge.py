"""Independent ZTF DR2 hard-negative audit, no score-dependent selection."""
from tap import *
def screen():
 a=pd.read_csv(P/'sources/snia_data.csv',index_col='ztfname')
 a=a[a.sub_type.isin(['91bg','iax','00cx','norm'])&a.iau_name.notna()&a.ra.notna()&a.dec.notna()]
 a=a[~a.index.duplicated(False)&~a.iau_name.duplicated(False)]
 old=[];seen=set()
 for p in ['v101s/results/joint_parents.csv','v10/inputs/identity_records.csv.gz','v101s/results/parents.csv','v101s/results/outside_screen.csv','v101_102r/results/roster.csv','v101/sources/v97.csv','v101/sources/bts_screen.csv']:
  q=pd.read_csv(R/p,low_memory=False)
  if p.endswith('bts_screen.csv'):q=q[q.protected|q.ambiguous|q.other_archive]
  for k in ['object_id','oid','parent','aliases']:
   if k in q:seen.update(q[k].dropna().astype(str).str.lower().str.split('|').explode())
  if 'ra' in q and 'dec' in q:old.append(q[['ra','dec']].apply(pd.to_numeric,errors='coerce').dropna())
 for f in ['osc','external']:
  q=table(S/(f+'.csv'));old.append(q[['ra','dec']]);seen.update(q.index.str.lower())
  if 'parent' in q:seen.update(q.parent)
 pos=cKDTree(sky(pd.concat(old))).query(sky(a))[0]*206265
 peer=cKDTree(sky(a)).query(sky(a),k=2)[0][:,1]*206265
 a=a[~a.index.str.lower().isin(seen)&~a.iau_name.str.lower().isin(seen)&(pos>3)&(peer>3)]
 a=a.sample(frac=1,random_state=1739)
 a=pd.concat([a[a.sub_type!='norm'],a[a.sub_type=='norm'].head(120)]).copy()
 a['type']=a.sub_type.map({'norm':'SN Ia-normal','91bg':'SN Ia-91bg-like','iax':'SN Iax','00cx':'SN Ia-00cx'})
 a['ebv']=a.mwebv
 a.index.name='oid';a[['ra','dec','type','ebv','iau_name']].to_csv(S/'challenge.csv')
 print('eligible',a.sub_type.value_counts().to_dict(),flush=True)
 return sorted(a.index)
if __name__=='__main__':
 ids=screen()
 with ThreadPoolExecutor(2) as ex:print(list(ex.map(work,[(ids[i:i+50],'detection') for i in range(0,len(ids),50)])))
