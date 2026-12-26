"""Finite-budget observation support test. Fixed before evaluating the two alternate schedules."""
from base_f import *
sys.path.insert(0,str(ROOT/'v101_102d_replication'))
from common_d import U,V,G,B
def choose(a,mode):
    seen=[a[0,:4]];ix=[0];anchor=np.nan
    tried={(int(a[0,0]),int(a[0,1]))}
    for j,p in enumerate(a[1:],1):
        t,b=p[:2];stamp=(int(t),int(b))
        if len(ix)==7 or t-a[0,0]>90:break
        two=B.usable(np.array(seen))
        if mode=='avoid_duplicate' and not two and stamp in tried:continue
        if mode=='new_night' and not two and any(int(d[0])==int(t) and d[2]>=3*d[3] for d in seen):continue
        if two and t-anchor<5:continue
        ix.append(j);tried.add(stamp)
        # No visibility of forced photometry or of detection success until after selecting the visit.
        if not p[4] and np.isfinite(p[2]):
            seen.append(p[:4])
            if np.isnan(anchor) and t-a[0,0]<=30:
                pairs=V.pairs(np.array(seen),0.)
                pairs=pairs[pairs[:,2]<=.25]
                if len(pairs):anchor=a[0,0]+pairs[0,0]
    return np.array(ix)
def run():
    h,Y,sp,ref=load();h=h[sp];y=Y[sp];base=ref[sp]
    a=pd.read_csv(C/'schedules.csv',float_precision='round_trip')
    s=a[a['mode']=='guard'].set_index('object_id').loc[h.index]
    curves=joblib.load(C/'streams.joblib');events=pd.read_csv(C/'timed_events.csv')
    cost={oid:w.cost.to_numpy() for oid,w in events.groupby('object_id')}
    rows=[];stats=[]
    for policy in ['avoid_duplicate','new_night']:
        xx=[];pp=[];use=[];v=base.copy()
        for i,(oid,row) in enumerate(h.iterrows()):
            visits,limits=curves[oid]
            g=choose(visits,'guard')
            assert np.array_equal(g,np.fromstring(s.selected.iloc[i],dtype=int,sep=' '))
            j=choose(visits,policy);a=visits[j];d=a[np.isfinite(a[:,2]),:4]
            assert j[0]==0 and len(j)<=7 and np.all(np.diff(j)>0)
            available=B.usable(d);match=np.array_equal(g,j)
            if not match:
                if available:
                    a1,b1=G.vec(d,limits,row.MWEBV);xx.append(a1);pp.append(b1);use.append(i)
                else:v[i]=[np.nan,np.nan,np.nan,-1]
            assert (not match) or (available==(base[i,3]>=0))
            p=V.pairs(d,row.MWEBV)
            rows.append(dict(policy=policy,id=oid,same=match,original=base[i,3]>=0,usable=available,attempts=len(j)-1,seconds=cost[oid][j[1:]].sum(),
                before_seconds=s.seconds.iloc[i],original_attempts=s.spent.iloc[i],repeat=len(p)>=2 and np.ptp(p[:,0])>=5,selected=' '.join(map(str,j))))
        use=np.asarray(use)
        for k in range(5):
            ix=h.fold.to_numpy()[use]==k
            if ix.any():v[use[ix]]=G.frozen(k,np.array(xx)[ix],np.array(pp)[ix])['conditional']
        np.savez_compressed(P/(policy+'.npz'),ids=h.index.to_numpy(str),v=v)
        q=pd.DataFrame(rows[-len(h):]);c=q.before_seconds.notna()&q.seconds.notna()
        stats.append(dict(policy=policy,changed=sum(~q.same),gained=sum(q.usable&~q.original),lost=sum(~q.usable&q.original),
            attempts=q.attempts.sum(),original_attempts=q.original_attempts.sum(),both_costs=sum(c),seconds_delta=(q.seconds-q.before_seconds)[c].sum(),repeats=sum(q['repeat']),**U.metric(y,v)))
        print(policy,stats[-1],flush=True)
    save(rows,'visit_choices');save(stats,'schedule_results')
if __name__=='__main__':run()
