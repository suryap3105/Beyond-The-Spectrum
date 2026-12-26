from base5 import *
def run():
 sys.path.insert(0,str(R/'v101_102j'))
 from base_j import G,F,B
 h,_,sp,_=F.load();v=joblib.load(R/'v101_102j/views.joblib')
 bank=np.load(R/'v101_102j/frozen.npz');old=table(P/'ledger.csv')
 d=h[['parent','quality','fold']].copy();d['score']=np.nan
 d.loc[old.index,'score']=old.H_p_Ibc
 for k in range(5):
  tr,ca,th,te=F.roles(h,k)
  assert not np.intersect1d(np.r_[tr,ca,th],te).size
  rows=[];ix=[]
  forecast=np.load(R/f'v104c/results/forecasts/fold{k:02}.npz')
  temp=forecast['terms'][list(forecast['keys']).index('conditional'),0,:,0]
  assert (temp>0).all()
  vi=old[old.fold.eq(k)&old.H_p_Ibc.notna()].index
  cc=old.loc[vi,'H_p_II']+old.loc[vi,'H_p_Ibc'];cond=old.loc[vi,'H_p_Ibc']/cc
  d.loc[vi,'raw_Ibc']=expit(logit(cc.clip(1.e-12,1-1.e-12))/temp[0])*expit(logit(cond.clip(1.e-12,1-1.e-12))/temp[1])
  for o in h.index[te]:
   if not h.at[o,'quality']:continue
   pts=v[o]['H']
   if not B.usable(pts):continue
   rows.append(G.vec(pts,np.empty((0,3)),h.at[o,'MWEBV'])[0]);ix.append(o)
  if ix:
   xx=np.asarray(rows,dtype='f4')
   pred,_=F.frozen(xx,k);d.loc[ix,'score']=pred(xx)[:,2]
   d.loc[ix,'raw_Ibc']=pred(xx,raw=True)[:,2]
  d.loc[d.fold==k,'cut']=float(bank['cut'+str(k)])
  print(k,len(ix),flush=True)
 d['logit']=logit(d.score.clip(.0001,.9999));d['margin']=d.score-d.cut;d['native']=d.score>=d.cut
 d['rank']=d.groupby('quality').score.rank(ascending=False,na_option='bottom')
 d['percentile']=d.groupby('quality').score.rank(pct=True,na_option='top')
 d['role']=table(O/'roles.csv').role
 d['variance']=np.nan;d['n_unseen_models']=d.score.notna().astype(int)
 d['source']=np.where(sp,'original OOF','scheduled replay no archival limits')
 assert np.array_equal(d.loc[old.index,'native'],old.H_call)
 write(d.rename_axis('oid').reset_index(),'H_oof.csv')
if __name__=='__main__':run()
