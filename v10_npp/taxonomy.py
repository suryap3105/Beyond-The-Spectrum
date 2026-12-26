"""Never overwrite the frozen family. Subtype fields are supervision or audit only."""
from registry import *
def subtype(t):
 v=str(t).lower().replace('sn ','').replace(' ','').replace('-','')
 if v.startswith('ia'):
  if '91bg' in v:return '91bg'
  if '02cx' in v or v.startswith('iax'):return 'Iax'
  if '00cx' in v:return '00cx'
  if v in ('ia','ianorm','ianormal'):return 'Ia_unspecified' if v=='ia' else 'normal'
  return 'Ia_other'
 if v=='iin':return 'IIn'
 if v=='iib':return 'IIb'
 if v in ('iip','iil','iip/l'):return 'IIP_L'
 if v.startswith('ii'):return 'II_other'
 if v in ('ib/c','ibc','ic/b','ibpec'):return 'Ibc_unspecified'
 if v=='ibn':return 'Ibn'
 if v=='ib':return 'Ib'
 if v in ('icbl','icbroad'):return 'Ic_BL'
 if v=='ic':return 'Ic'
 return 'unknown'
groups=[['normal','91bg','Iax','00cx','Ia_other','Ia_unspecified'],['IIP_L','IIn','IIb','II_other'],['Ib','Ic','Ic_BL','Ibn','Ibc_unspecified']]
labels=sum(groups,[])
family={k:i for i,g in enumerate(groups) for k in g}
def typ(t):
 s=subtype(t)
 return ['Ia','II','Ibc'][family[s]] if s in family else ''
def drsub(s):
 if pd.isna(s):return 'Ia_unspecified'
 return {'norm':'normal','91bg':'91bg','iax':'Iax','00cx':'00cx'}.get(str(s).lower(),'Ia_other')
def reconcile():
 h=table(R/'v101s/results/joint_parents.csv')
 a=h[['parent','truth','subtype','fold','quality','source','trigger','classification_receipt_mjd']].copy()
 t=tns().rename(columns={'declination':'dec'});b=bts()
 w=pd.read_csv(R/'v101_102r/sources/wise.csv',skipinitialspace=True,low_memory=False)
 w=w[w.Public.eq('Y')&w['Spec. type'].eq('Object')].copy()
 w['parent']=norm(w['IAU name'])
 w=w.rename(columns={'Obj. RA':'ra','Obj. DEC':'dec'})
 w=w[w.parent.isin(a.parent)].copy()
 w['sep']=np.linalg.norm(sky(w)-sky(h.set_index('parent').loc[w.parent]),axis=1)*206265
 w=w[w.sep<=3]
 a['wise']=a.parent.map(w.groupby('parent')['Obj. Type'].agg(lambda v:'|'.join(sorted(set(v.astype(str).str.strip())))))
 a['spectra']=a.parent.map(w.groupby('parent')['Spec. ID'].agg(lambda v:' '.join(map(str,sorted(set(v.dropna().astype(int)))))))
 a['instruments']=a.parent.map(w.groupby('parent').Instrument.agg(lambda v:'|'.join(sorted(set(v.astype(str))))))
 wb=w[w.parent.isin(h[(~h.quality)&(h.truth=='Ibc')].parent)]
 wb[['parent','Spec. ID','Obj. Type','Obs-date','Instrument','Source group','sep']].to_csv(O/'spectrum_records.csv',index=False)
 a['tns_sep']=np.linalg.norm(sky(h)-sky(t.reindex(a.parent)),axis=1)*206265
 a['tns']=a.parent.map(t.type).where(a.tns_sep<=3)
 a['bts']=b.type.reindex(a.index).where(b.parent.reindex(a.index)==a.parent)
 a['bts_name']=b.parent
 a['release']=table(R/'v10/inputs/dataset_spec_pruned.csv').CLASS
 for k in ['training','tests']:a[k]=table(R/('v101_102r/sources/'+k+'.csv')).iloc[:,0]
 z=pd.read_csv(P/'sources/snia_data.csv',index_col='ztfname')
 z=z[~z.index.duplicated(False)].reindex(a.index)
 a['dr2_name']=z.iau_name.str.lower()
 a['dr2']=z.sn_type.where(a.dr2_name.eq(a.parent))
 a['dr2_sub']=z.sub_type.where(a.dr2_name.eq(a.parent))
 a['branch']=a.subtype.map(subtype)
 a.loc[a.dr2.notna()&a.truth.eq('Ia'),'branch']=a.dr2_sub.map(drsub)
 a['mismatch']=a.dr2_name.notna()&a.dr2_name.ne(a.parent)
 def review(r):
  vals=[]
  for k in ['tns','wise','bts','release','training','tests']:
   vals.extend([v for v in str(r[k]).split('|') if typ(v)])
  if pd.notna(r.dr2):vals.append('SN Ia')
  dis=any(typ(t)!=r.truth for t in vals)
  fine={subtype(t) for t in vals if 'unspecified' not in subtype(t)}
  if 'unspecified' not in subtype(r.subtype):fine.add(subtype(r.subtype))
  if r.mismatch:return 'identity_conflict'
  if dis:return 'family_conflict'
  if len(fine)>1:return 'subtype_difference'
  if 'unspecified' in subtype(r.subtype):return 'unspecified'
  if len(vals)<2:return 'single_or_missing'
  return 'catalogue_concordance'
 a['status']=a.apply(review,axis=1)
 a['proposed']=np.select([a.status.eq('family_conflict'),a.mismatch,a.status.eq('subtype_difference')],
   ['obtain blind spectral adjudication','separate sky neighbours and observing dates','verify subtype against spectra'],'retain')
 a['eligible']=~a.status.isin(['family_conflict','identity_conflict'])
 # Subtype disagreements back off to an unresolved child, retaining explicit DR2 annotations on the side.
 bad=a.status.eq('subtype_difference')&a.dr2.isna()
 a.loc[bad,'branch']=a.truth.map({'Ia':'Ia_unspecified','II':'II_other','Ibc':'Ibc_unspecified'})
 assert (a.branch.map(family).values==a.truth.map({'Ia':0,'II':1,'Ibc':2}).values).all()
 a.index.name='oid';a.to_csv(O/'taxonomy.csv')
 q=a[~a.quality&a.truth.eq('Ibc')]
 assert len(q)==83
 q.to_csv(O/'ibc83.csv');a[a.proposed.ne('retain')].to_csv(O/'proposals.csv')
 print(q.status.value_counts().to_dict());print(q[q.status.isin(['family_conflict','identity_conflict','subtype_difference'])][['parent','subtype','tns','wise','bts','dr2']].head(16))
 print(a.branch.value_counts().to_dict())
if __name__=='__main__':reconcile()
