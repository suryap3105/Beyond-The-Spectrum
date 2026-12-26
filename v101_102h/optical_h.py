"""Only measured g and r points from the two public optical tables, without R substitutions."""
from acquire_h import *
def run():
    v=csv('broad_frame');rows=[];clean={};measure=[]
    files={'iptf16asu':('asu.src','16asu.tex','Whitesides 2017'),'iptf17cw':('cw.src','Cors515.tex','Corsi 2017')}
    for r in v.itertuples():
        role='prior' if r.prior else 'index_only'
        if r.id not in files or r.prior:
            rows.append(dict(id=r.id,role=role));continue
        file,key,author=files[r.id];obs=[]
        for lineno,line in enumerate(content(file,key),1):
            if not re.match(r'^\s*57\d{3}\.',line):continue
            u=[z.replace('$','').replace('\\\\','').strip() for z in line.split('&')]
            if len(u)<4 or u[2] not in ('g','r') or '>' in u[3]:continue
            match=re.fullmatch(r'([0-9.]+)\s*\\pm\s*([0-9.]+)',u[3])
            assert match,line
            mag,err=map(float,match.groups());assert 10<mag<32 and 0<err<1.
            t=float(u[0]);b=int(u[2]=='r')
            f=10**(.4*(27.5-mag))
            obs.append([t,b,f,f*.4*np.log(10)*err])
            measure.append(dict(id=r.id,mjd=t,band=u[2],mag=mag,error=err,instrument=u[4] if len(u)==5 else u[1],line=lineno,file=file))
        # Rounded MJDs coincide in the P60 table. Average flux without assuming independence.
        groups=defaultdict(list)
        for time,band,flux,error in obs:groups[time,band].append([flux,error])
        obs=[[t,b,np.mean([v[0] for v in z]),max(v[1] for v in z)] for (t,b),z in groups.items()]
        a,g,b,n,span=prepare(obs,before=58119);valid=min(g,b)>=3 and n>=5 and span>=10
        if valid:clean[r.id]=a
        rows.append(dict(id=r.id,role='train' if valid else 'support_hold',ref=author,type=r.type,source='Palomar',g=g,r=b,nights=n,span=span,points=len(a)))
    table(measure,'published_photometry')
    out=table(rows,'broad_disposition');print(out[out.role=='train'].to_string(index=False),flush=True)
    np.savez_compressed(D/'broad_data.npz',**clean)
if __name__=='__main__':run()
