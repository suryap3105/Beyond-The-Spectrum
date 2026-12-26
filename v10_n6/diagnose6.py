"""Post hoc case analysis. Outputs are never used to train or choose thresholds."""
from core6 import *
from scipy.spatial.distance import cdist
def run():
 a=table(O/'fusion_transition_audit.csv');f=table(O/'miss34.csv')
 e=table(O/'explanations.csv');m=table(O/'recovery34.csv')
 h=table(O/'calibrated.csv.gz').loc[a.index];c=table(V/'roles.csv').loc[a.index]
 neg=a.truth.ne('Ibc');test=a.loc[neg]
 b=pd.read_csv(V/'envelope_features.csv').query("arm=='full'").set_index('oid').loc[a.index]
 out=f[['parent','branch','evidence_state','H_reclaimed','CC','env','H_p','n','span','colour_count','snr','peak_inside','r_dm15','peak_mag','z_diagnostic','negative_rank','rotation','missing_signal']].copy()
 out=out.join(e[['same_schedule_model','colour','coverage','morphology','shift_largest']]).join(b[['g_n','r_n','nights','red_rise_coverage','red_decline_coverage','red_late_coverage','obs_C_coverage','obs_post_coverage','first_color','last_color','dc_z','frac_g']])
 out['above_CC_env']=np.sum((test.CC.values[:,None]>=f.CC.values)&(test.env.values[:,None]>=f.env.values),axis=0)
 out['H_weak_both']=f.H_CC.lt(.5)&f.CC.lt(.5)
 for k in ['H','conditional','equal']:
  for cat in ['Ia','II']:
   x=test.loc[test.truth==cat,k].values
   out[k+'_ahead_'+cat]=(x[:,None]>=f[k].values).sum(0)
 for k in ['H','CC','nested','guard','rank_fusion','half_balanced','half_rank_fusion']:
  out[k+'_ahead']=(h.loc[neg,k].values[:,None]>=h.loc[f.index,k].values).sum(0)
  for budget in BUD:
   for tag in ['', '_runs']:
    key=k+tag+str(budget)
    if key in m:out[key]=m[key]
 # Describe the required observations by information availability, before inspecting matches.
 reasons=['H already selected','no paired colour','less than 8 points','under 15 days','no red day-15 decline','observed decline']
 out['review']=np.select([f.H_reclaimed,~f.observed_colour,f.n<8,f.span<15,f.r_dm15.isna()],reasons[:-1],reasons[-1])
 out['weak_both']=out.CC.lt(.5)&out.env.lt(.5)
 out['lead']=np.select([out.H_reclaimed,out.rank_fusion56,out.guard56],['H','rank fusion at secondary','guard at secondary'],'no gain in these arms')
 def obsfeat(z):
  return np.c_[np.log1p(z.n),np.log1p(z.span),np.log1p(z.snr.clip(lower=0)),np.log1p(z.colour_count),z.observed_colour.astype(float),z.peak_mag]
 x=obsfeat(a);med=np.nanmedian(x,0);x=(np.where(np.isfinite(x),x,med)-med)/np.nanstd(x,0)
 contrasts=[]
 for cat in ['Ia','II']:
  for tail in [False,True]:
   eligible=a.truth.eq(cat)&((a.H_gap56>0)|(a.equal_gap56>0) if tail else True)
   z=a[eligible];dist=cdist(x[a.index.get_indexer(f.index)],x[eligible])
   for i,o in enumerate(f.index):
    for j in np.argsort(dist[i])[:3]:
     t=z.iloc[j]
     contrasts.append(dict(oid=o,parent=f.at[o,'parent'],class_group=cat,hard_only=tail,matched=z.index[j],control=t.parent,subtype=t.branch,distance=dist[i,j],CC=t.CC,env=t.env,n=t.n,span=t.span,snr=t.snr,colour_count=t.colour_count,dCC=f.at[o,'CC']-t.CC,dEnv=f.at[o,'env']-t.env,H_margin=f.at[o,'H']-t.H))
 save(contrasts,'matched_controls.csv')
 out=out.sort_values(['evidence_state','negative_rank'])
 save(out.reset_index(),'case_review.csv')
 groups={'weak_CC':a.evidence_state.eq('weak CC')&a.outcome.eq('FN'),'H_hits':a.truth.eq('Ibc')&(a.H_gap32>0),'N5_hits':a.outcome.eq('TP'),'weak_CC_negative':neg&(a.CC<.5),'hard_negative':neg&(a.H_gap56>0),'new_FP':neg&a.transition56.eq('fusion only'),'N5_miss':a.outcome.eq('FN')}
 rows=[]
 for name,mask in groups.items():
  z=a[mask]
  rows.append(dict(group=name,nparents=len(z),**z[['CC','env','H_p','n','span','snr','peak_inside','peak_mag','z_diagnostic','colour_count']].median().to_dict(),no_colour=sum(~z.observed_colour),few=sum(z.n<8),short=sum(z.span<15),decline=z.r_dm15.count(),host=sum(z.portable.eq(True)),both_weak=sum((z.CC<.5)&(z.env<.5))))
 save(rows,'case_summary.csv')
 # Complement period and cadence tests in the main calibration table.
 rows=[]
 for k in ['H','CC','nested','rank_fusion']:
  for name,mask in dict(early=c.trigger.lt(59580),late=c.trigger.ge(59580),no_colour=~a.observed_colour,few=a.n.lt(8),weak=a.CC.lt(.5),observed=a.observed_colour,short=a.span.lt(15),host_known=c.host_known,bright=a.peak_mag.lt(18.5)).items():
   q=h[mask];y=a.truth[mask].eq('Ibc');p=q['p_'+k]
   if len(q):rows.append(dict(model=k,stratum=name,n=len(q),obs=y.mean(),expected=p.mean(),brier=((y-p)**2).mean(),**metrics(y.values,q[k+'32'].values)))
 save(rows,'additional_shifts.csv')
 u=out[out.CC.lt(.5)]
 print(pd.DataFrame(pd.read_csv(O/'case_summary.csv')).round(3).to_string(index=False))
 print(u.groupby('review').parent.agg(','.join).to_string())
 print(u[['conditional_ahead_Ia','conditional_ahead_II','above_CC_env','H_weak_both','red_decline_coverage','colour','coverage','morphology','same_schedule_model']].median().round(3))
 print('negative counts',u.above_CC_env.min(),u.above_CC_env.max(),'H low CC',sum(u.H_weak_both),'color impact',sum(u.colour>.5),'shape',sum(u.morphology>.5))
 print(pd.DataFrame(contrasts).query("oid in @u.index").groupby(['class_group','hard_only'])[['dCC','dEnv','H_margin','distance']].median().round(3))
if __name__=='__main__':run()
