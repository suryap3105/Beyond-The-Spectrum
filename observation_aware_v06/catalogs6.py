from retrieve import *
records=[]
urls={
 "blast_spec.csv":"https://zenodo.org/records/16953206/files/frankenblast_spectroscopic_SN_sample.csv?download=1",
 "blast_hosts.csv":"https://zenodo.org/records/16953206/files/frankenblast_SN_sample_hosts.csv?download=1",
 "ghost.csv":"https://ghost.ncsa.illinois.edu/static/GHOST.csv",
 "ghost_code.txt":"https://raw.githubusercontent.com/alexandergagliano/astro_ghost/master/astro_ghost/ghostHelperFunctions.py",
}
def fetch(task):
    k,u=task
    rec=dict(name=k,url=u,utc=dt.datetime.now(dt.timezone.utc).isoformat())
    try:
        r=requests.get(u,timeout=(10,45));rec["status"]=r.status_code
        if r.ok and b"," in r.content[:2048] and b"<html" not in r.content[:2048].lower():
            with (P/k).open("xb") as f:f.write(r.content)
            rec.update(sha256=hashlib.sha256(r.content).hexdigest(),size=len(r.content))
            print(k,len(r.content),r.content[:198])
    except requests.RequestException as e:rec["error"]=type(e).__name__
    return rec
if __name__=="__main__":
    with ThreadPoolExecutor(3) as pool:records=list(pool.map(fetch,urls.items()))
    (P.parent/"catalogs.json").write_text(json.dumps(records,indent=2),encoding="utf8")
    print([(r["name"],r.get("status")) for r in records])
