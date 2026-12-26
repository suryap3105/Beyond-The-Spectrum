"""Screen physical identities, assign native passbands, and persist disjoint object manifests."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.votable import parse_single_table
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
from v8_fetch import OUT, DATA, family
from v8_recovery import alerts
from v7_data import OUT as OLD,normalize
from v7_features import historic,broad


def filters():
    p=pd.read_csv(OLD/"response_curves.csv.gz")
    for short in "gri":
        d=parse_single_table(str(DATA/("ztf_"+short+".xml"))).to_table()
        add=pd.DataFrame(dict(profile="ztf_"+short,wavelength=d[d.colnames[0]],transmission=d[d.colnames[1]]))
        if len(add)<10 or add.transmission.max()<=0:raise ValueError(short)
        p=pd.concat([p,add],ignore_index=True)
    return p


def profile(b,system):
    if system in ("ps1","ztf"):return ("mds_" if system=="ps1" else "ztf_")+b
    return b if b in ("B","V") else ("csp_" if system=="csp" else "sloan_")+b


def coordinates(d):
    return SkyCoord(d.ra.to_numpy(),d.dec.to_numpy(),unit="deg")


def dust(c):
    gal=c.galactic;out=np.empty(len(c))
    for mask,side in [(gal.b.deg>=0,"north"),(gal.b.deg<0,"south")]:
        if not mask.any():continue
        with fits.open(DATA/("dust_"+side+".fits")) as hd:
            w=WCS(hd[0].header);x,y=w.all_world2pix(gal.l.deg[mask],gal.b.deg[mask],0)
            out[mask]=.86*map_coordinates(hd[0].data.astype("float32"),[y,x],order=1,mode="nearest")
    return out


def build():
    filters().to_csv(OUT/"responses.csv.gz",index=False)
    cat=pd.read_csv(OUT/"intake_before_photometry.csv").rename(columns={"RA":"ra","DEC":"dec"}).set_index("NAME")
    if not cat.index.is_unique:raise ValueError("Duplicate catalog ID")
    old=pd.read_csv("results/phase_v6/yse_screen.csv.gz")
    hist=pd.concat([pd.read_csv(x) for x in [*Path("runs/peak_transfer").glob("*_hosts.csv"),
        Path("runs/peak_transfer/host_sensitivity/external_hosts.csv"),Path("runs/sparse_ii/external_hosts.csv")]])
    oldpos=pd.concat([old,hist],ignore_index=True).dropna(subset=["ra","dec"])
    c=coordinates(cat);_,sep,_=c.match_to_catalog_sky(coordinates(oldpos))
    _,duplicate,_=c.match_to_catalog_sky(c,nthneighbor=2)
    known=set(old.object_id.map(normalize))|{normalize(s.split("_")[-1]) for s in hist.object_id}
    known.update(pd.read_csv("data/das2024_peak_truth.csv").source.map(normalize))
    for filename in ("results/phase_v5/broad_intake.csv","results/phase_pilot/control_hosts.csv"):
        known.update(pd.read_csv(filename).object_id.map(normalize))
    bts=pd.read_csv(DATA/"bts_until_2023.csv").drop_duplicates("ZTFID").set_index("ZTFID")
    cat["iau"]=cat.index.map(bts.IAUID);cat["BTS_type"]=cat.index.map(bts.type)
    cat["nearest_prior_arcsec"]=sep.arcsec;cat["nearest_peer_arcsec"]=duplicate.arcsec
    cat["MWEBV"]=dust(c);bad=[];hosts=[];visits=[]
    for oid,r in cat.iterrows():
        why=""
        if r.nearest_prior_arcsec<3 or normalize(r.iau) in known:why="prior or control overlap"
        elif r.nearest_peer_arcsec<3:why="ambiguous internal identity"
        elif pd.isna(r.iau) or str(r.iau).strip() in ("-","---",""):why="missing independent BTS alias"
        elif family(str(r.BTS_type)) and family(str(r.BTS_type))!=r.truth:why="discordant spectroscopic family"
        p=alerts(oid)
        if not why:
            if len(p):
                d=SkyCoord(p.ra.median(),p.dec.median(),unit="deg").separation(SkyCoord(r.ra,r.dec,unit="deg")).arcsec
                if d>2:why="alert centroid mismatch"
            red=p[(p.band=="Y")&(p.flux/p.error>=4)]
            if len(red)<2:why="insufficient r detections"
        if not why:
            epoch=red.loc[red.flux.idxmax(),"mjd"]
            p=p[(p.mjd>=epoch-50)&(p.mjd<epoch+180)].copy()
            if len(p)<4:why="insufficient window"
        if why:bad.append((oid,why));continue
        p["band"]=p.band.map(dict(X="g",Y="r",Z="i"));visits.append(p.assign(object_id=oid))
        hosts.append(dict(object_id=oid,iau=r.iau,ra=r.ra,dec=r.dec,truth=r.truth,subtype=r.CLASS,
            redshift=r.Z,zerr=.001,ebverr=.01,MWEBV=r.MWEBV,epoch=epoch,system="ztf",role=r.role))
    cat.to_csv(OUT/"screen.csv")
    pd.DataFrame(bad,columns=["object_id","reason"]).to_csv(OUT/"excluded.csv",index=False)
    hosts=pd.DataFrame(hosts);visits=pd.concat(visits,ignore_index=True)
    if hosts.iau.map(normalize).duplicated().any():raise ValueError("BTS alias collision")
    for role in ("train","reserve"):
        hh=hosts[hosts.role==role];pp=visits[visits.object_id.isin(hh.object_id)]
        hh.to_csv(OUT/(role+"_ztf_hosts.csv"),index=False);pp.to_csv(OUT/(role+"_ztf_visits.csv.gz"),index=False)
    print(hosts.groupby(["role","truth"]).size(),flush=True)


def dataset(name):
    if name=="broad5":
        h,p=broad()
        return h.assign(truth="Ibc"),p
    if name in ("train","reserve"):
        return (pd.read_csv(OUT/(name+"_ztf_hosts.csv"),index_col="object_id"),pd.read_csv(OUT/(name+"_ztf_visits.csv.gz")))
    if name in ("yse_train","evaluation"):
        key="train" if name=="yse_train" else name
        h=pd.read_csv(OLD/(key+"_hosts.csv"),index_col="object_id")
        if key=="train":
            labels=pd.read_csv(OLD/"training_labels.csv",index_col="object_id")
        else:labels=pd.read_csv("results/phase_v6/yse_screen.csv.gz").set_index("object_id")
        phot=pd.read_csv(OLD/(key+"_flux.csv.gz"))
        if key=="train":
            recovered=pd.read_csv(OUT/"recovered_native_visits.csv.gz")
            recovered=recovered[recovered.band.isin(list("griz"))].join(h.epoch,on="object_id")
            recovered=recovered[(recovered.mjd>=recovered.epoch-50)&(recovered.mjd<recovered.epoch+180)]
            phot=pd.concat([phot[~phot.object_id.isin(recovered.object_id)],recovered[phot.columns]],ignore_index=True)
        return h.join(labels[["truth","subtype"]]),phot
    h,p=historic(name)
    labels=pd.read_csv(OLD/"predictions.csv.gz").query("cohort==@name and model=='V7'").set_index("object_id")
    return h.drop(columns=["truth"],errors="ignore").join(labels[["truth"]]),p


if __name__=="__main__":build()
