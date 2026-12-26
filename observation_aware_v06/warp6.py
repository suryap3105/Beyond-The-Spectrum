from retrieve import *
if __name__=="__main__":
    rows=[]
    with (V/"origins/three_pi.csv").open(encoding="utf8") as f:obs=list(csv.DictReader(f))
    for i,parent in [(16,"PS1-14qg"),(11,"CSS140222:141104+253050")]:
        for l in (P/f"warp{i}.txt").read_text().splitlines()[1:]:
            c=l.split()
            if not any(o["parent"]==parent and c[4]==o["band"] and abs(float(c[5])-float(o["mjd"]))<.002 for o in obs):continue
            url="https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?"+urlencode(dict(red=c[7],x=c[2],y=c[3],size=240,wcs=1,format="fits"))
            rec=dict(url=url,parent=parent,mjd=c[5],file=c[8],utc=dt.datetime.now(dt.timezone.utc).isoformat())
            try:
                r=requests.get(url,timeout=25)
                rec["status"]=r.status_code
                if r.ok and r.content.startswith(b"SIMPLE"):
                    with (P/c[8]).open("xb") as f:f.write(r.content)
                    rec["sha256"]=hashlib.sha256(r.content).hexdigest()
                    print(len(r.content),c[8],flush=True)
                    print([r.content[i:i+80].decode("ascii","ignore").strip() for i in range(0,5760,80) if r.content[i:i+6].strip() in [b"NAXIS1",b"EXPTIM",b"BITPIX",b"MJD-OB",b"CRPIX1",b"EXPOSU",b"FILTER"]])
            except requests.RequestException as e:rec["error"]=type(e).__name__
            rows.append(rec)
    (P.parent/"warp_candidates.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    print(rows)
