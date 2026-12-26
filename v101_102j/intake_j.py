from osc_j import *
from acquire_j import *
def main():
    lock();data=[];points=[];priors=[]
    lib=read(raw())
    for b in ['g','rp']:
        for k in ['Ib','Ic','Ic-bl','IIb']:
            series={c:numeric(x.state[2],x.state[-1]) for c,x in lib[b][k].items()}
            for j,t in enumerate(series['t']):
                if t in [-5,0,5,10,15,20]:
                    priors.append(dict(band=b,subtype=k,phase=t,median=-series['rollingMedian'][j],iqr=series['rollingPc75'][j]-series['rollingPc25'][j]))
    table(priors,'template_spread')
    for n,kind,ng,nr,path in select():
        s=osc(n);vals=lambda k:[q['value'] for q in s.get(k,[])]
        aliases=[x for x in vals('alias') if '<' not in x]+[n]
        parent=n.lower().removeprefix('sn')
        ra=dec=np.nan
        if vals('ra') and vals('dec'):
            p=SkyCoord(vals('ra')[0],vals('dec')[0],unit=('hourangle','deg'))
            ra=p.ra.deg;dec=p.dec.deg
        if n=='iPTF15dtg':
            prior=pd.read_csv(PRE/'search.csv').set_index('suffix').loc['15dtg']
            ra=prior.ra;dec=prior.dec;aliases+=prior.alias_list.split('|')
        spec=len(s.get('spectra',[]));labels=set(vals('claimedtype'))
        phot=[]
        for l in file(TE,path).decode('latin1').splitlines():
            v=l.split()
            if v and v[0] in ('gl','rl'):
                t,err,mag=float(v[1]),float(v[-2]),float(v[-1])
                if 30000<t<65000 and 0<err<.36 and 8<mag<28:
                    phot.append([t,int(v[0]=='rl'),10**(.4*(27.5-mag)),.4*np.log(10)*err*10**(.4*(27.5-mag))])
        a=np.array(sorted(phot),float).reshape(-1,4)
        if len(a):a=a[np.r_[True,(np.diff(a[:,0])>2/86400)|(np.diff(a[:,1])!=0)]]
        for row in a:points.append([n,*row])
        x=V.pairs(a,0.) if len(a) else np.empty((0,5))
        v=x[x[:,2]<=.25,0];gaps=v[:,None]-v
        data.append(dict(name=n,parent=parent,ra=ra,dec=dec,alias_list='|'.join(sorted(set(aliases))),hint='',multi_id=False,spectra=spec,claimed='|'.join(sorted(labels)),kind=kind,concordant=labels=={kind},g=sum(a[:,1]==0),r=sum(a[:,1]==1),pairs=len(v),repeat=bool(((gaps>=3)&(gaps<=5)).any())))
    table(pd.DataFrame(points,columns=['name','mjd','band','relative_flux','sigma']),'literature_points')
    q=pd.DataFrame(data).set_index('name');j=q.ra.notna();w=q[j].copy()
    x=veto(w)
    for path in [PRE/'exclusions.csv.gz',D/'exclusions.csv.gz']:
        old=pd.read_csv(path);x|=B.veto(w,old)|B.veto(w.assign(parent=w.alias_list+'|'+w.parent),old)
    q['prior']=True;q.loc[j,'prior']=x
    q['screen']=~q.prior&q.concordant&q.spectra.gt(0)&q.g.ge(5)&q.r.ge(5)
    q['V11_eligible']=False
    table(q.reset_index(),'literature')
    print(q.loc[~q.prior,['kind','claimed','spectra','g','r','pairs','repeat','screen']].to_string())
    print(q[['prior','screen','repeat']].sum())
    a=w.assign(aliases=w.alias_list,stage='J_literature',V11_eligible=False)
    a[['ra','dec','aliases','parent','stage','V11_eligible']].to_csv(D/'literature_exclusions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
if __name__=='__main__':main()
