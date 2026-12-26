from retrieve import *
from time import sleep
def more():
    for i in (8,11):yield list(x for x in tasks() if x[0]==f"sky{i}.jpg")[0]
    for i in (11,16,20,21,22):
        lines=(P/f"mast{i}.txt").read_text().splitlines()
        record=next(s.split() for s in lines[1:] if s.split()[4]=="i")
        url="https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?"+urlencode(dict(red=record[7],x=record[2],y=record[3],size=240,wcs=1,asinh=1,format="jpg"))
        yield f"stack{i}.jpg",url
if __name__=="__main__":
    log=[]
    for item in more():
        log.append(get(item));sleep(1)
    (P.parent/"images.json").write_text(json.dumps(log,indent=2),encoding="utf8")
    print([(r["name"],r.get("size"),r.get("status")) for r in log])
