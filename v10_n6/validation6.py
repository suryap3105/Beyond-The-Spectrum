"""Validation summaries. All output is downstream of prediction and evaluation."""
from core6 import *
from scipy.stats import beta
from sklearn.metrics import roc_auc_score,average_precision_score
def diagrams():
 x=pd.read_csv(O/'reliability.csv')
 buf=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="746" viewBox="0 0 1180 746"><rect width="1180" height="746" fill="#fcfcfa"/><g font-family="Arial" fill="#172c3c">']
 def txt(x,y,s,size=14):buf.append(f'<text x="{x}" y="{y}" font-size="{size}">{s}</text>')
 def line(x,y,a,b,c,width=1):buf.append(f'<path d="M{x} {y}L{a} {b}" stroke="{c}" stroke-width="{width}"/>')
 txt(30,37,'Ibc reliability after shared calibration',25);txt(30,65,'Horizontal axis shows mean predicted risk. Vertical axis shows observed frequency with exact 95% binomial intervals. Numbers give event counts.')
 for i,p in enumerate(['OOF','chronological']):
  for j,k in enumerate(['H','CC','nested']):
   u=x[(x.panel==p)&(x.method==k)]
   X=75+380*j;Y=380+314*i;w=225
   txt(X,Y-w-28,('Development' if not i else 'Chronological')+'   /   '+['H','H + CC','Nested residual'][j],17)
   for t in [0,.25,.5,.75,1]:
    line(X,Y-w*t,X+w,Y-w*t,'#d5dde1')
    txt(X-37,Y-w*t+5,str(t),12);txt(X+w*t-5,Y+18,str(t),12)
   line(X,Y,X+w,Y-w,'#728999');line(X,Y,X,Y-w,'#728999')
   for a in u.itertuples():
    at=X+a.pred*w;v=Y-a.obs*w
    line(at,Y-a.lower*w,at,Y-a.upper*w,'#067a80',2)
    buf.append(f'<circle cx="{at}" cy="{v}" r="4" stroke="white" fill="#005b61"/>')
    txt(at+6,v-4,str(a.n),10)
 buf.append('</g></svg>')
 with (O/'reliability.svg').open('x',encoding='utf8') as f:f.write(''.join(buf))
def run():
 a=table(O/'fusion_transition_audit.csv')
 m=pd.read_csv(O/'comparison.csv')
 u=m.query("rule in ('rank','fixed') and panel in ('OOF','chronological')").copy()
 u['strict']=(u.net>0)&u.lost.eq(0)&u.deltaFP.le(0)
 u['within_budget']=u.FPR.le(u.budget/1410)
 u['paired_supported']=u.strict&u.paired_p.lt(.05)
 save(u.groupby('method').agg(passed_cells=('strict','sum'),all_cells=('strict','all'),all_caps=('within_budget','all'),any_supported=('paired_supported','any')).reset_index(),'screening.csv')
 perf=[]
 for label,panel in [('OOF',a),('chronological',table(Q/'panel.csv')),('enriched',table(Q/'sensitivity/panel.csv'))]:
  x=table(O/'calibrated.csv.gz').loc[panel.index]
  for model in ['H','CC','nested','rank_fusion','guard']:
   for b in BUD:
    y=panel.truth.eq('Ibc').values
    call=rankcall(x[model].values,y,b)
    recall=pd.Series(call[y]).groupby(panel.branch[y].to_numpy()).mean()
    perf.append(dict(panel=label,method=model,budget=b,branches=len(recall),macro_recall=recall.mean(),ordinary_detected=sum(call&panel.branch.isin(['Ib','Ic'])),ordinary_total=sum(panel.branch.isin(['Ib','Ic'])),**metrics(y,call)))
 save(perf,'balanced_recall.csv')
 # Distinct DES screening and envelope comparisons. Z and spectral tags are audit-only.
 des=pd.read_csv(O/'des_registry.csv',low_memory=False)
 des['role']=np.select([~des.eligible,des.pool.eq('history'),des.truth.isna()],['excluded','previously studied','unresolved or outside'],'new catalogue comparison')
 des['train']=False;des['qualification']=False
 des['has_photometry']=des.eligible
 des['verified_spectrum_in_hand']=False
 save(des[['oid','alias','ra','dec','host','pool','role','known_DES','prior_alias','prior_arcsec','duplicate_host','peer_arcsec','trigger','span','g','r','i','matched','code','branch','redshift','z_source','has_photometry','verified_spectrum_in_hand','train','qualification']],'research_roster.csv.gz')
 f=table(O/'matched_i_features.csv');sc=pd.read_csv(O/'matched_des_scores.csv')
 ris=[]
 for task in ['CC','Ibc','envelope']:
  w=sc.pivot(index='oid',columns='arm',values=task)
  d=f.join(w);d['difference']=d.C2-d.C1;d['z_band']=np.select([d.z.le(0),d.z.le(.15),d.z.le(.45)],['absent','low','middle'],'beyond grid')
  if task=='envelope':d=d[d.truth.ne('Ia')]
  for (p,k,z),g in d.groupby(['pool','branch','z_band']):
   row=dict(task=task,pool=p,branch=k,redshift=z,n=len(g),median_gain=g.difference.median())
   for key in ['ri','delta_ri','i_decline','i_flattening']:
    row[key]=g[key].median() if g[key].notna().any() else np.nan;row[key+'_n']=g[key].count()
   ris.append(row)
 save(ris,'red_band_diagnostics.csv')
 # Magnitude proxy with one shared low-z distance convention for the real and synthetic arms.
 from astropy.cosmology import FlatLambdaCDM
 q=pd.read_csv(O/'forward_samples.csv.gz');good=q.z.gt(0)
 dm=FlatLambdaCDM(H0=70,Om0=.3).distmod(q.z[good].values).value
 for k,w in [('g',3.3),('r',2.29)]:
  q.loc[good,k+'_Mproxy']=q.loc[good,k+'peak']-dm-w*q.loc[good,'ebv']
 save(q.groupby(['family','domain'])[['g_Mproxy','r_Mproxy','host_av','ebv','z','snr']].agg(['count','median']).rename(columns=lambda s:s).pipe(lambda a:a.set_axis(['_'.join(v) for v in a.columns],axis=1)).reset_index(),'luminosity_proxy.csv')
 b=pd.read_csv(O/'balanced_templates.csv')
 results=[]
 for stop,g in b.groupby('stop'):
  for label,sel in [('all',g),('ordinary',g[g.branch.isin(['Ib','Ic'])|g.truth.eq('II')])]:
   y=sel.truth=='Ibc';v=sel.score
   results.append(dict(days=stop,sample=label,n=len(y),AUC=roc_auc_score(y,v),AP=average_precision_score(y,v),**metrics(y.values,rankcall(v.values,y.values,32))))
 save(results,'empirical_control.csv')
 rows=[]
 for b in BUD:
  for panel in ['OOF','chronological']:
   for rule in ['rank','fixed']:
    r=u.query("budget==@b and method=='nested' and rule==@rule and panel==@panel").iloc[0]
    rows.append((panel+' '+rule+' '+str(b),'pass' if r.strict and r.within_budget and r.paired_supported else 'fail',f'{r.TP} TP / {r.FP} FP, gained {r.gain}, lost {r.lost}, added {r.fp_added} FP, removed {r.fp_removed} FP'))
 rows.extend([('equal fusion','unresolved','paired intervals include zero'),('candidate','hold','H unchanged, no deployment'),('rank stability','fail','nested correction median pairwise rho below 0.9'),('calibration','unverified','nine calibration positives, 295 threshold negatives'),('DES ordinary Ib/Ic','blocked',str(sum(des.role.eq("new catalogue comparison")&des.branch.isin(["Ib","Ic"])))+' newly eligible ordinary Ib/Ic'),('physical','fail','future residuals and prior sensitivity, no external parameter truth'),('shadow','fail','opportunities only, no logged attempt costs or independent policy test'),('precision','fail','50/83 recall at 70 percent standardized precision not demonstrated'),('qualification','blocked','0 blind reserve events established, minimum 100 Ibc and representative negatives'),('V11','closed','no promotion')])
 save(pd.DataFrame(rows,columns=['gate','status','evidence']),'qualification_gates.csv')
 diagrams()
 print(pd.DataFrame(results).round(3))
if __name__=='__main__':run()
