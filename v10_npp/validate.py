"""Score the sequestered archive after hashing the model and policy."""
from model import *
from policy import summary
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def seal():
 inputs=[D/z for z in ('protocol.json','model.py','policy.py','taxonomy.py','validate.py','registry.py','build.py','audit_pp.py')]
 inputs+=[O/n for n in ['taxonomy.csv','scores.csv.gz','sequential_cuts.csv']]+[S/'external.csv',S/'osc.csv',S/'challenge.csv']
 lock=D/'seal.json'
 snap={str(p.relative_to(D)):sha(p) for p in inputs}
 if lock.exists():assert json.loads(lock.read_text())==snap,'Version changed since freeze'
 else:lock.write_text(json.dumps(snap,indent=2))
def osc(r):
 j=next(iter(json.load(gzip.open(S/'osc'/(r.Index+'.json.gz'))).values()))
 if not j.get('spectra'):return None
 fam={family.get(subtype(k.get('value'))) for k in j.get('claimedtype',[])}-{None}
 if len(fam)!=1 or family.get(subtype(r.label)) not in fam:return None
 points=[]
 for t in j.get('photometry',[]):
  try:
   if t.get('upperlimit') or t.get('model') or str(t.get('u_time','MJD'))!='MJD':continue
   b=str(t.get('band','')).strip().replace("'",'')
   if b not in ['g','r']:continue
   dt=float(t['time']);m=float(t['magnitude']);em=float(t['e_magnitude'])
   if not (54800<dt<58200 and 0<em<.362 and 5<m<27):continue
   flux=10**(.4*(27.5-m));points.append([dt,int(b=='r'),flux,.4*np.log(10)*em*flux])
  except (KeyError,ValueError,TypeError):pass
 if not points:return None
 return pd.DataFrame(points).sort_values(0).drop_duplicates([0,1]).values
def make():
 bank=np.load(N/'bank.npz')['flux'].transpose(1,2,0).copy()
 r=[];meta=[];skipped=[]
 for key,file in [('ZTF','external'),('OSC','osc'),('DR2','challenge')]:
  a=table(S/(file+'.csv'))
  for row in a.itertuples():
   name=row.Index;lbl=row.type if key!='OSC' else row.label
   cl=subtype(lbl)
   if cl not in family:skipped.append((name,'taxonomy'));continue
   d=raw(name,row.ra,row.dec) if key!='OSC' else osc(row)
   if d is None or not len(d):skipped.append((name,'no usable photometry or unresolved'));continue
   d=d[(d[:,2]>=3*d[:,3])&np.isfinite(d).all(axis=1)]
   if not len(d):skipped.append((name,'no trigger'));continue
   d=d[d[:,0]-d[0,0]<=90]
   if len(d)<2:skipped.append((name,'one detection'));continue
   if not np.isfinite(pd.to_numeric(row.ebv,errors='coerce')):skipped.append((name,'missing reddening'));continue
   y=family[cl]
   for day in days:
    b=d[d[:,0]-d[0,0]<=day]
    r.append(dict(kind='external',phase='external',day=day,**pack(name,b,float(row.ebv),bank)))
   meta.append(dict(oid=name,domain=key,branch=cl,truth=['Ia','II','Ibc'][y],trigger=d[0,0],
                    classification_receipt_mjd=np.nan,source_type=lbl,n=len(d),ra=row.ra,dec=row.dec))
 m=pd.DataFrame(meta).set_index('oid');assert m.index.is_unique
 h=table(R/'v101s/results/joint_parents.csv')
 assert m.index.intersection(h.index).empty and cKDTree(sky(h)).query(sky(m))[0].min()*206265>3
 assert not set(m.index.str.lower().str.replace('^sn','',regex=True))&set(h.parent)
 assert cKDTree(sky(m)).query(sky(m),k=2)[0][:,1].min()*206265>3
 m.to_csv(O/'validation_parents.csv')
 write(pd.DataFrame(skipped,columns=['oid','reason']),'validation_exclusions.csv')
 print('Independent parents',pd.crosstab(m.domain,m.truth))
 return m,pd.DataFrame(r)
def run():
 seal()
 m,ext=make()
 q=fit(ext).query("role=='external'").copy()
 assert q.groupby(['oid','day']).size().eq(5).all()
 r=pd.read_csv(O/'sequential_cuts.csv')
 results=[]
 for domain,u in m.groupby('domain'):
  e=q[q.oid.isin(u.index)]
  if domain!='DR2':summary(e,u,r,domain)
  s=e[e.day.eq(90)].groupby('oid').mean(numeric_only=True).loc[u.index]
  from audit_pp import metrics
  if domain!='DR2':
   for k in ['broad','sub']:results.append(dict(domain=domain,model=k,**metrics(s,k,u)))
  for k in ('broad','sub'):
   call=s[k+'_Ibc']>=s['static56']
   u=u.assign(**{k+'_call':call,k+'_Ibc':s[k+'_Ibc']})
  u.to_csv(O/(domain+'_validation.csv'))
 write(pd.DataFrame(results),'external_metrics.csv')
 print(pd.DataFrame(results).round(4).to_string(index=False))
if __name__=='__main__':run()
