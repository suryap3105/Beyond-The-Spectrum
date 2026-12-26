"""Post-freeze coverage audit. No new event selection and no model changes."""
from lib4 import *
from axes4 import sky4
from evaluate4 import typ,subtype,freeze
def main():
 freeze()
 m=table(T/'outcomes.csv')
 data=[]
 for y in (2024,2025,2026):
  tab=pd.DataFrame(json.load(gzip.open(R/f'v101_102e/sources/sn{y}.gz'))).rename(columns=lambda k:k.removeprefix('d:')).rename(columns={'declination':'dec'})
  tab=tab[tab.discoverydate.str[:10].lt('2026-12-01')].copy()
  tab['parent']=tab.fullname.str.replace('^SN ','',regex=True).str.lower()
  tab=tab[tab.parent.isin(m.parent)].copy()
  tab[['ra','dec']]=tab[['ra','dec']].apply(pd.to_numeric,errors='coerce')
  data.append(tab)
 a=pd.concat(data).drop_duplicates(['parent','type','ra','dec'])
 a=a[~a.parent.duplicated(False)].set_index('parent').reindex(m.parent)
 a.index=m.index
 m['sep']=np.linalg.norm(sky4(a)-sky4(m),axis=1)*206265.
 m['registry_type']=a.type.where(m.sep<=3)
 m['tns_family']=m.registry_type.map(lambda v:typ(v) if str(v).startswith('SN I') else '')
 m['status']=np.select([m.truth.ne('unresolved')&m.tns_family.eq(m.truth),m.truth.ne('unresolved')&m.tns_family.ne(''),m.truth.ne('unresolved'),m.source_type.eq('-')&m.tns_family.ne(''),m.source_type.ne('-')],['concordant','conflict','BTS_only','TNS_only','out_of_scope'],'unresolved')
 m['augmented_truth']=m.truth.where(m.status.isin(['concordant','BTS_only']),m.tns_family.where(m.status.eq('TNS_only')))
 save(m.reset_index(),'registry_audit.csv')
 print(pd.crosstab(m.status,m.panel));print(pd.crosstab(m.augmented_truth,m.panel))
if __name__=='__main__':main()
