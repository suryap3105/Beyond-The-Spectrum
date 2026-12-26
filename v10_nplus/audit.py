from nplus_common import *
from scipy.spatial import cKDTree
from itertools import combinations
def similarity(full,ids,rows):
 # Shared detection bins are a descriptive resemblance, never evidence of identity.
 mat=[]
 for o in ids:
  d=full[o];t,b,f,e=d.T;det=f>=3*e
  ix=np.floor((t-t[0])[det]/5).astype(int)*2+b[det].astype(int)
  v=np.full(38,np.nan)
  for i in np.unique(ix):v[i]=np.median(f[det][ix==i])
  mat.append(v/np.nanmax(v))
 m=np.array(mat);pairs=[]
 for o in rows.index:
  i=ids.get_loc(o)
  valid=np.isfinite(m)&np.isfinite(m[i])
  shared=valid.sum(1);union=(np.isfinite(m)|np.isfinite(m[i])).sum(1)
  rms=np.sqrt(np.nansum((m-m[i])**2,axis=1)/np.maximum(1,shared))
  overlap=(shared>=5)&(shared/union>=.7)&(valid[:,0::2].sum(1)>=2)&(valid[:,1::2].sum(1)>=2)
  for j in np.flatnonzero(overlap&(rms<=.10)):
   if j==i:continue
   pairs.append(dict(oid=o,other=ids[j],other_added=ids[j] in rows.index,n=shared[j],jaccard=shared[j]/union[j],rmse=rms[j]))
 p=pd.DataFrame(pairs,columns=['oid','other','other_added','n','jaccard','rmse']);write(p,'analogues.csv')
 return p

def run():
 h,y,sp,ids=data();s=scores();m=mapevents()
 q=pd.read_csv(out/'scores.csv.gz').query("model=='fusion'")
 v=pd.read_csv(out/'visits.csv.gz').query("arm=='F' and day==90")
 t=v.merge(q,on=['oid','view']).merge(pd.read_csv(out/'observability.csv.gz'),on=['oid','view']).set_index('oid').loc[ids]
 ref=pd.read_csv(J/'redshift.csv',index_col='oid').reindex(ids)
 z=ref.z.where(ref.matched.eq(True)&ref.z.between(.001,.35))
 g=pd.read_csv(S/'hosts.csv',dtype={'galaxy':str,'specid':str},index_col=0,low_memory=False).loc[ids]
 active=pd.read_csv(B/'hosts.csv',index_col=0).loc[ids].active
 a=h.loc[ids,['parent','truth','subtype','source','MWEBV','spec_obs','spec_record','trigger','classification_receipt_mjd']].join(
  m[['group','target']]).join(t)
 a['spectrum_day']=a.spec_obs-a.trigger
 a['record_day']=a.spec_record-a.trigger
 for key in ['H','joint','fusion','full_joint','full_fusion']:
  a[key+'_call']=s[key].decision==2
  for c in ['p_Ia','p_II','p_Ibc']:a[key+'_'+c]=s[key][c]
 a['argmax']=np.array(['Ia','II','Ibc'])[np.argmax(a[['p_Ia','p_II','p_Ibc']].values,1)]
 a['strong_H_Ia']=a.H_p_Ia>=.9
 a['margin']=a.p_Ibc-a.cut56
 a['added']=~a.H_call&a.full_fusion_call;a['lost']=a.H_call&~a.full_fusion_call
 a['host']=active
 a['association']=np.select([g.galaxy.isna(),g.discordant.eq(True),g.assoc_weight.lt(.5)|g.rival_weight.ge(.2),~active,active&g.assoc_weight.lt(.8)],
  ['none','discordant','ambiguous','other_inactive','moderate'],'strong')
 a=a.join(g[['galaxy','assoc_weight','rival_weight','null_weight','n_candidates','offset_norm','z','ze','photo_z','spec_z','second_z','second_galaxy']])
 a['reference_z']=z;a['z_diff']=abs(z-g.z)
 a['z_outlier']=a.z_diff>np.maximum(.01,3*g.ze)
 a['z_covered']=z.notna()&g.ze.notna()&g.z.notna()
 for x in ['mask_z','silence_host','audit_z']:a['below_'+x]=a[x]<a.cut56
 for val,tag in [(0.,'zero'),(.75,'lower'),(1.25,'higher')]:
  a['dust_'+tag]=q[q.scale==val].set_index('oid').p_Ibc
  assert a['dust_'+tag].notna().all()
 a['dust_sensitive']=a[['dust_lower','dust_higher']].min(1)<a.cut56
 a['route']=np.select([a.fusion_call,a.full_joint_call,a.below_silence_host],
   ['already_sparse_fusion','full_photometry_also','host_term_required'],'fusion_calibration_or_interaction')
 a['effect']=np.where(a.below_silence_host,'host_needed','survives_without_host')
 a['prior_spec']=a.spectrum_day.le(90)
 a['receipt_by_90']=a.classification_receipt_mjd.le(a.trigger+90)
 a['nearest_arcsec']=cKDTree(xyz(h)).query(xyz(h.loc[ids]),k=2)[0][:,1]*206265
 a['alias_duplicate']=h.parent.duplicated(False).loc[ids]
 r=pd.read_csv(R/'v10_qml/results/recovery_map.csv',index_col='oid').reindex(ids)
 a['review42']=r.review_alternating42.eq(True)
 a['compact']=r.compact_all90_call.eq(2)
 a['reconciliation']=np.select([a.truth!='Ibc',a.target,a.compact&a.review42,a.compact,a.review42,a.group=='ever14'],
  ['negative','remaining52','both','compact','review','ever14'],'unresolved')
 assert not (a.reconciliation=='unresolved').any()
 old=pd.read_csv(B/'union_additions.csv').query("model=='full_fusion'")
 assert set(old.oid)==set(a[a.added].index)
 _,full,*_=joblib.load(B/'observed.joblib')
 p=similarity(full,ids,a[a.added])
 a['analogue_count']=p.groupby('oid').size().reindex(ids,fill_value=0)
 a['added_analogues']=p[p.other_added==True].groupby('oid').size().reindex(ids,fill_value=0)
 a['flat_output']=(a[['p_Ia','p_II','p_Ibc']].max(axis=1)<.6)
 a.index.name='oid'
 write(a.reset_index(),'ledger.csv')
 pos=a[a.added&(a.truth=='Ibc')];fp=a[a.added&(a.truth!='Ibc')]
 assert (len(pos),len(fp))==(15,41)
 write(fp.reset_index(),'false41.csv');write(pos.reset_index(),'gains15.csv')
 for k in ['association','route','truth','argmax','peak']:print(k,fp[k].value_counts().to_dict())
 for k in [fp,fp[fp.truth=='Ia'],fp[fp.truth=='II'],pos]:
  print(len(k),k[['host','full_joint_call','fusion_call','strong_H_Ia','flat_output','z_covered','z_outlier','below_silence_host','below_mask_z','below_audit_z','dust_sensitive','prior_spec','receipt_by_90','alias_duplicate','repeat']].sum().to_dict(),
   'zero',sum(k.dust_zero<k.cut56),'near',sum(k.nearest_arcsec<3),'like',sum(k.analogue_count>0),'both',sum(k.added_analogues>0))
 print('FP Ia',pd.crosstab(fp.subtype,fp.argmax))
 print('z',fp.loc[fp.z_outlier|fp.below_audit_z,['parent','host','z','ze','reference_z','z_outlier','below_audit_z']].to_string(index=False))
 print('target',a.target.sum(),a[a.target&a.added].group.value_counts().to_dict())
if __name__=='__main__':run()
