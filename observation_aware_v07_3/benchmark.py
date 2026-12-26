"""CSP-I natural photometry vs published K-corrected maxima. No classifier input."""
from core import *
from phase import fit,arr,FAMILIES
import tarfile

def source():
    with tarfile.open(S/'csp.tar') as z:
        tex=z.extractfile('v9_refreport_twocol.tex').read().decode(errors='replace').splitlines()
    need('tmax_kcorr' in tex[1574] and '(r)' in tex[1581],'reference table changed')
    types={}
    for l in tex[1515:1574]:
        cols=l.split('&')
        if len(cols)>10 and cols[0].strip().startswith('20'):types[cols[0].strip()]=cols[3].strip()
    peaks={}
    for k,l in enumerate(tex[1587:1625],1588):
        cols=[i.strip() for i in l.split('&')]
        if len(cols)<10 or not cols[0].startswith('20'):continue
        m=re.fullmatch(r'([\d.]+)\(([\d.]+)\)',cols[5])
        peaks[cols[0]]=(k,cols[5],float(m[1])+2450000 if m else None)
    with tarfile.open(CSP) as z:lines=z.extractfile('ASCII_tables/Tab4.ascii.dat').read().decode().splitlines()
    points=defaultdict(lambda:defaultdict(list))
    for l in lines[3:]:
        e=l.split()
        if not e:continue
        if len(e)==1:n=e[0];continue
        need(len(e)==13,'Swope row')
        for b,j in [('r',5),('g',3),('i',7)]:
            if number(e[j]) is None or not (number(e[j+1]) or 0)>0:continue
            y=10**(-.4*(float(e[j])-20))
            points[n][b].append((float(e[0]),y,y*.4*np.log(10)*float(e[j+1])))
    return points,types,peaks
def build(out):
    g=out/'benchmark'
    points,types,peaks=source();screen=[];trials=[];fallback=[];gp=[]
    for ix,n in enumerate(sorted(set(points)|set(peaks))):
        line,literal,ref=peaks.get(n,(None,'',None))
        d=points.get(n,{})
        status='NO_DIRECT_REFERENCE' if ref is None else 'NO_R_DATA' if not d.get('r') else 'INCLUDED'
        screen.append(dict(name=n,subtype=types.get(n,''),tex_line=line,literal_r=literal,jd=ref,status=status,development_only=True))
        if status!='INCLUDED':continue
        origin=min(t for group in d.values() for t,y,e in group)
        for mode in ['dense','half_r','third_noise','outage']:
            bands={}
            rng=np.random.default_rng(7300+ix)
            for b in ['r','g','i']:
                subset=[x for x in d[b] if 0<=x[0]-origin<=80]
                if not subset:continue
                t,y,e=arr(subset);s=np.sqrt(e.diagonal())
                if mode=='half_r' and b=='r':keep=np.arange(len(t))%2==0
                elif mode=='outage' and b=='r':keep=abs(t-t[y.argmax()])>6
                elif mode=='third_noise':
                    keep=np.arange(len(t))%3==0
                    y+=s*rng.normal(size=len(y));s*=np.sqrt(2)
                else:keep=np.ones(len(t),bool)
                bands[b]=(t[keep],y[keep],np.diag(s[keep]**2))
            # Post hoc comparator. The maximum sampled flux is always defined with data.
            t,y,c=bands['r']
            fallback.append(dict(name=n,mode=mode,reference=ref,day=float(t[y.argmax()]) if len(t) else None,
                error=float(t[y.argmax()]-ref) if len(t) else None))
            gp.append(dict(name=n,mode=mode,subtype=types.get(n,''),ref_jd=ref,**smoother(t,y,c,73000+ix)))
            for fam in FAMILIES:
                for method in ('single','multi'):
                    sample=bands if method=='multi' else {'r':bands['r']}
                    result,_=fit(sample,fam,73000+ix,64)
                    ok=result['status']=='EXPLORATORY'
                    trials.append(dict(name=n,subtype=types.get(n,'unknown'),mode=mode,family=fam,method=method,
                        n_r=len(sample['r'][0]),bands=result['bands'],lags=result.get('lags',{}),ref_jd=ref,status=result['status'],
                        peak=result.get('best'),lo=result.get('low'),hi=result.get('high'),chi=result.get('reference_chi'),
                        error=result['best']-ref if ok else None,covered=int(result['low']<=ref<=result['high']) if ok else None))
    table(g/'screen.csv',screen);table(g/'trials.csv',trials)
    stats=[];pairs=[]
    for mode in sorted(set(x['mode'] for x in trials)):
        for fam in FAMILIES:
            selected=[x for x in trials if x['mode']==mode and x['family']==fam]
            for sub in ['all']+sorted(set(x['subtype'] for x in selected)):
                subset=[x for x in selected if sub=='all' or x['subtype']==sub]
                for method,v in by(subset,'method').items():
                    ok=[x for x in v if x['error']!=None]
                    ae=np.abs([x['error'] for x in ok])
                    stats.append(dict(mode=mode,family=fam,subtype=sub,method=method,n=len(v),usable=len(ok),
                        failure=1-len(ok)/len(v),median_abs=np.median(ae) if ok else None,p90_abs=np.percentile(ae,90) if ok else None,
                        bias=np.mean([x['error'] for x in ok]) if ok else None,coverage=np.mean([x['covered'] for x in ok]) if ok else None,
                        median_width=np.median([x['hi']-x['lo'] for x in ok]) if ok else None))
            for n,v in by(selected,'name').items():
                x,y=v
                pairs.append(dict(mode=mode,family=fam,name=n,single=x['status'],multi=y['status'],
                    delta_abs=abs(y['error'])-abs(x['error']) if None not in [x['error'],y['error']] else None))
    table(g/'metrics.csv',stats);table(g/'paired.csv',pairs)
    table(g/'sampled_max.csv',fallback)
    diagnostic=[]
    for mode in sorted(set(x['mode'] for x in trials)):
        for fam,method in [('sampled','r')]+[(f,k) for f in FAMILIES for k in ('single','multi')]:
            q=[x for x in trials if x['mode']==mode and x['family']==fam and x['method']==method and x['peak']!=None]
            diffs=[x['peak']-x['ref_jd'] for x in q] if q else []
            spans=[x for x in q if x['lo']!=None]
            if fam=='sampled':diffs=[x['error'] for x in fallback if x['mode']==mode and x['error']!=None]
            diagnostic.append(dict(mode=mode,family=fam,method=method,attempted=len([x for x in screen if x['status']=='INCLUDED']),
                numeric=len(diffs),median_abs=np.median(np.abs(diffs)) if diffs else None,bias=np.mean(diffs) if diffs else None,
                p90_abs=np.percentile(np.abs(diffs),90) if diffs else None,spans=len(spans),
                contains_reference=sum(x['lo']<=x['ref_jd']<=x['hi'] for x in spans),
                median_width=np.median([x['hi']-x['lo'] for x in spans]) if spans else None,qualification_weight=0))
    table(g/'posthoc_numeric.csv',diagnostic)
    table(g/'posthoc_gp.csv',gp)
    metrics=[]
    for mode,group in by(gp,'mode').items():
        valid=[x for x in group if x['status']=='BRACKETED']
        delta=np.array([x['best']-x['ref_jd'] for x in valid])
        metrics.append(dict(mode=mode,attempted=len(group),bracketed=len(valid),median_abs=np.median(abs(delta)) if valid else '',
            p90_abs=np.percentile(abs(delta),90) if valid else '',contains_reference=sum(x['lo']<=x['ref_jd']<=x['hi'] for x in valid),
            median_width=np.median([x['hi']-x['lo'] for x in valid]) if valid else '',approved=False))
    table(g/'gp_summary.csv',metrics)
    common=[]
    for x in gp:
        if x['status']!='BRACKETED':continue
        y=[u for u in trials if u['name']==x['name'] and u['mode']==x['mode']]
        if len(y)!=4 or any(u['peak']==None for u in y):continue
        obs,=[u for u in fallback if u['name']==x['name'] and u['mode']==x['mode']]
        common.append(dict(name=x['name'],mode=x['mode'],subtype=x['subtype'],sampled=abs(obs['error']),gp=abs(x['best']-x['ref_jd']),
            **{u['family']+'_'+u['method']:abs(u['peak']-u['ref_jd']) for u in y}))
    table(g/'matched_errors.csv',common)

def smoother(t,y,C,seed):
    """Post hoc Matérn 3/2 GP. Fixed ten-day length. Never changes the original gate."""
    rec=dict(best=None,lo=None,hi=None,status='SPARSE',approved=False)
    if len(t)<5:return rec
    scale=max(np.max(abs(y)),np.median(np.sqrt(C.diagonal())))
    grid=np.arange(t[0],t[-1],.25)
    def kernel(a,b):
        d=np.sqrt(3)*abs(a[:,None]-b[None,:])/10
        return (1+d)*np.exp(-d)
    k=kernel(t,t)+C/scale**2
    cross=kernel(grid,t)
    w=np.linalg.solve(k,cross.T).T
    mean=w@(y/scale)
    L=np.linalg.cholesky(kernel(grid,grid)-w@cross.T+np.eye(len(grid))*1e-9)
    samples=mean[:,None]+L@np.random.default_rng(seed).normal(size=(len(grid),128))
    maxima=grid[np.argmax(samples,axis=0)]
    lo,hi=np.percentile(maxima,[5,95]);best=grid[np.argmax(mean)]
    return dict(best=best,lo=lo,hi=hi,status='BRACKETED' if t[1]<best<t[-2] else 'BOUNDARY',approved=False)
