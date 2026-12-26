"""Read only historical CSP-I tables from named members, never extract archives."""
from pathlib import Path
import sys, tarfile, re, hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v10_n8_qualification_101"))
from frozen import pd,np,sha,csv,dump,verify,insist
from reconcile import archive,identity_keys,norm,sky,cKDTree
from astropy.coordinates import SkyCoord
import astropy.units as u

SRC=HERE/"public"
URL="https://csp.obs.carnegiescience.edu/data/"
FILES={"CSP_Photometry_DR3.tgz":URL+"CSP_Photometry_DR3.tgz",
       "CSPI_SE_SN_photometry.tar":URL+"CSPI_SE_SN_photometry.tar",
       "stritzinger.tgz":"https://arxiv.org/src/1707.07616"}


def lines(t,name):
    member=t.getmember(name)
    insist(member.isfile() and member.size<10000000, "Unexpected input member")
    return t.extractfile(member).read().decode("latin1").splitlines()


def coord(ra,dec):
    p=SkyCoord(ra.strip(),dec.replace("$","").strip(),unit=(u.hourangle,u.deg))
    return p.ra.deg,p.dec.deg


def photometry():
    objects={}
    rows=[]
    def add(oid,t,band,y,e):
        if y=="INDEF" or e=="INDEF":
            return
        mag,err=float(y),float(e)
        insist(np.isfinite([mag,err,t]).all() and 10<mag<30 and 53000<t<56000, "Unexpected photometry")
        if err<=0:
            return
        f=10**(.4*(27.5-mag))
        sigma=f*np.log(10)*.4*err
        rows.append([oid,t,band,f,sigma,int(f>=3*sigma),"CSP-I"])
    with tarfile.open(SRC/"stritzinger.tgz") as t:
        for l in lines(t,"tables/Tab1.tex"):
            if not l.startswith("20"):continue
            a=[s.strip() for s in l.split("&")]
            subtype=a[-3].replace("$-$","_")
            insist(subtype in ("IIb","Ib","Ic","Ic_BL"), "Unknown SE designation")
            objects["SN"+a[0]]=(*coord(a[1],a[2]),a[3].replace("$",""),subtype,"II" if subtype=="IIb" else "Ibc")
    with tarfile.open(SRC/"CSPI_SE_SN_photometry.tar") as t:
        for l in lines(t,"ASCII_tables/Tab4.ascii.dat")[3:]:
            v=l.split()
            if not v:continue
            if len(v)==1:
                oid="SN"+v[0]
                insist(oid in objects, "Missing SE metadata "+oid)
            else:
                for j,b in [(3,"g"),(5,"r")]:
                    add(oid,float(v[0])-2400000.5,b,*v[j:j+2])
    with tarfile.open(SRC/"CSP_Photometry_DR3.tgz") as t:
        for l in lines(t,"DR3/tab1.dat")[1:]:
            if not l.strip() or l.startswith("#"):continue
            a=l.split("\t")
            oid="SN"+a[0].strip()
            insist(oid not in objects,"Duplicate event")
            objects[oid]=(*coord(a[1],a[2]),a[3].strip(),"WD_family","WD")
        for l in lines(t,"DR3/SN_photo.dat"):
            if not l.strip():continue
            oid,band,jd,mag,err=l.split()
            if band in ("g","r"):
                insist(oid in objects,"Missing DR3 metadata "+oid)
                add(oid,float(jd)+52999.5,band,mag,err)
    m=pd.DataFrame.from_dict(objects,orient="index",columns=["ra","dec","host_id","subtype","family"]).rename_axis("oid").reset_index()
    v=pd.DataFrame(rows,columns=["oid","mjd","band","flux","sigma","detected","survey"]).sort_values(["oid","mjd","band"])
    insist(m.oid.is_unique and len(m)==168 and set(v.oid)<=set(m.oid),"Release inventory mismatch")
    v=v.drop_duplicates().reset_index(drop=True)
    v["visit_id"]=["csp-"+str(i) for i in v.index]
    return m,v


def screen(m,v):
    verify(__import__("json").loads((HERE.parent/"v10_n8_qualification_101/evidence/identity_inputs.json").read_text()))
    a=archive()
    names=set()
    for row in a.itertuples():
        names.update(identity_keys(row))
    old=a[a.ra.between(0,360)&a.dec.between(-90,90)]
    xyz=sky(m)
    m["prior_arcsec"]=np.rad2deg(2*np.arcsin(cKDTree(sky(old)).query(xyz)[0]/2))*3600
    m["prior_name"]=m.oid.map(norm).isin(names)
    m["peer_arcsec"]=np.rad2deg(2*np.arcsin(cKDTree(xyz).query(xyz,k=2)[0][:,1]/2))*3600
    m["first_mjd"]=m.oid.map(v.groupby("oid").mjd.min())
    m["status"]=np.select([m.prior_name,m.prior_arcsec<=3,m.peer_arcsec<=3,m.first_mjd.isna()],
                          ["prior_id","prior_sky","peer_sky","missing"],default="development_only")
    m["era"]=m.oid.str[2:6].astype(int)
    m["block"]=[norm(h) or norm(o) for h,o in zip(m.host_id,m.oid)]
    selected=m[m.status.eq("development_only")]
    v=v[v.oid.isin(selected.oid)].copy()
    v["day"]=v.mjd-v.oid.map(m.set_index("oid").first_mjd)
    return m,v[v.day.between(0,90)]


if __name__=="__main__":
    m,v=screen(*photometry())
    folder=HERE/"intake"
    print(pd.crosstab(m.subtype,m.status))
    print("visits",len(v),"parents",v.oid.nunique())
    csv(folder/"screen.csv",m)
    csv(folder/"visits.csv",v)
    dump(folder/"inputs.json",{k:dict(url=u,sha256=sha(SRC/k)) for k,u in FILES.items()})
