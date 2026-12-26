"""Read public archives only. Preserve responses with their actual status and a byte digest."""
from pathlib import Path
import hashlib,requests,datetime as dt,json,sys
from concurrent.futures import ThreadPoolExecutor
base=Path(__file__).resolve().parent/'inputs'
def collect(entry):
    name,url=entry
    r=dict(file=name,url=url,utc=dt.datetime.now(dt.timezone.utc).isoformat())
    try:
        with requests.get(url,timeout=(12,50),stream=True) as res:
            r.update(status=res.status_code,final=res.url,mime=res.headers.get("content-type"))
            if res.status_code==200:
                buf=bytearray()
                for b in res.iter_content(65536):
                    buf.extend(b)
                    if len(buf)>60_000_000:raise ValueError("size")
                (base/name).open("xb").write(buf)
                r.update(size=len(buf),sha256=hashlib.sha256(buf).hexdigest())
    except requests.RequestException as e:r["error"]=type(e).__name__
    print(name,r.get("status"),r.get("size"),r.get("error"),flush=True)
    return r

if __name__=="__main__":
    root=base/sys.argv[1]
    jobs=json.loads(root.read_bytes())
    assert all(Path(k).name==k and not (base/k).exists() and u.startswith("https://") for k,u in jobs.items())
    with ThreadPoolExecutor(3) as pool:
        data=list(pool.map(collect,jobs.items()))
    path=root.with_suffix(".log.json")
    if path.exists():path=root.with_suffix(".retry.json")
    path.open("x").write(json.dumps(data,indent=2))
