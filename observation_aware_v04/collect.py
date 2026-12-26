"""Download only the named historical Ib review leads, checking their pinned Git blobs."""
from base4 import *
from sources import trees,blob
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
def targets():
    d=read(D/"search/screen.csv")
    names=set(d.oid[(d.category=="Ib")&(d.status=="name_sky_clear")])
    assert len(names)==15
    result={}
    for file in trees():
        tree=json.loads(gzip.decompress(file.read_bytes()) if file.suffix==".gz" else file.read_bytes())
        repo=tree["url"].split("/")[5]
        assert repo.startswith("sne-")
        for f in tree["tree"]:
            name=f["path"].split(".json")[0]
            if name not in names:continue
            result[name]=dict(url="https://raw.githubusercontent.com/astrocatalogs/"+repo+"/master/"+quote(f["path"]),
                              blob=f["sha"],file=f["sha"]+".gz")
    assert set(result)==names,names-set(result)
    return result
def fetch(row):
    import requests
    p=P/"ib"/row["file"]
    if p.exists():
        assert blob(gzip.decompress(p.read_bytes()))==row["blob"]
        return
    response=requests.get(row["url"],timeout=(10,50))
    response.raise_for_status()
    assert blob(response.content)==row["blob"]
    with p.open("xb") as f:f.write(gzip.compress(response.content,mtime=0))
if __name__=="__main__":
    if sys.argv[1:]==["--download"]:
        z=jsonfile(P/"targets.json")
        assert z==targets()
        (P/"ib").mkdir(exist_ok=True)
        with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,z.values()))
        print("Verified",len(z),"historical OSC object files")
    else:dump(P/"targets.json",targets())
