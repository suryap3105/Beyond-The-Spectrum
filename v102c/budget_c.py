"""Equal-count, equal-band counterfactuals on actual observations. No magnitude, class or true peak in the scheduler."""
from measure_c import *
OPTIONS=['separate','first_pair','repeat_pair','both_pairs']
def choose(d):
    t=d[:,0]-d[0,0];b=d[:,1];night=np.floor(d[:,0])
    # Possible primary and companion observations. Always retain the trigger.
    anchors=[]
    for day in np.unique(night[t<=43]):
        j=np.flatnonzero(night==day)
        if not np.ptp(b[j]):continue
        a=j[0];k=j[(b[j]!=b[a])&(np.abs(t[j]-t[a])<=.5)]
        if len(k):anchors.append((a,k[0]))
    if len(anchors)<2:return None
    choices=[(abs(t[a]-10)+.5*abs(t[c]-t[a]-12),a,v,c,w) for a,v in anchors if t[a]<=20 for c,w in anchors if 5<=t[c]-t[a]<=22]
    for _,a,v,c,w in sorted(choices):
        blocked=np.isin(night,[night[0],night[a],night[c]])
        def alternatives(k):
            gap=abs(t-t[k])
            ix=np.flatnonzero(~blocked&(b==b[k])&(gap>=1)&(gap<=7))
            return ix[np.argsort(gap[ix],kind='stable')]
        p=alternatives(v);q=alternatives(w)
        u=[(abs(t[g]-t[v])+abs(t[r]-t[w]),g,r) for g in p for r in q if night[g]!=night[r] and t[g]<t[r]]
        if not u:continue
        _,g,r=min(u)
        core=sorted({0,a,c})
        banned=np.isin(night,[night[0],night[a],night[c],night[g],night[r]])
        for date in [38,60,4,22]:
            if len(core)>=5:break
            remaining=np.flatnonzero(~banned)
            if not len(remaining):break
            j=remaining[np.argmin(abs(t[remaining]-date))]
            if abs(t[j]-date)>12:continue
            core.append(j);banned|=night==night[j]
        schedules=[np.sort(core+[i,j]) for i,j in [(g,r),(v,r),(g,w),(v,w)]]
        for l,k in enumerate(schedules):
            assert k[0]==0 and len(np.unique(k))==len(k) and len(k)<=7
            assert np.array_equal(np.sort(b[k]),np.sort(b[schedules[0]]))
            assert len(k)-len(np.unique(night[k]))==[0,1,1,2][l]
        return np.stack(schedules),[t[a],t[c],t[g]-t[v],t[r]-t[w]]
    return None
def build():
    verify();h,a,obs,ebv=data();ids=h.index.append(a.index)
    idx=[];log=[];xx=[];ok=[];schedule=[]
    for i,((d,l),e) in enumerate(zip(obs,ebv)):
        result=choose(d[:,:2])
        if result is None:continue
        v,t=result;idx.append(i);schedule.append(np.pad(v,((0,0),(0,7-v.shape[1])),constant_values=-1))
        assert np.all(np.diff(d[:,0])>=-1.e-6)
        log.append(dict(i=i,object_id=ids[i],first=t[0],repeat=t[1],first_offset=t[2],repeat_offset=t[3],visits=v.shape[1],ng=sum(d[v[0],1]==0)))
        row=[];support=[]
        for j in v:
            y=d[j]
            good=B.usable(y);support.append(good)
            if not good:row.append(np.full(94,np.nan));continue
            f=profile(y,l,e)[1]
            row.append(np.r_[B.summarize(y,e),f[:11],f[13:28]])
        xx.append(row);ok.append(support)
        if len(log)%500==0:print(len(log),'matched',flush=True)
    np.savez_compressed(R/'budget.npz',i=idx,plans=schedule,ok=ok,X=np.array(xx,dtype='f4'),names=OPTIONS)
    dump(pd.DataFrame(log),'schedule')
    print(len(log),'matched',np.sum(ok,0))
if __name__=='__main__':build()
