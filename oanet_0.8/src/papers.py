"""Fetch author papers from arXiv, retaining the public PDFs as local-only cache."""
from common import *
import requests
with run("reference","paper-source"):
    dest=ROOT/"data/raw/literature"
    dest.mkdir(exist_ok=True)
    sources=[]
    with requests.Session() as s:
        s.trust_env=False
        for aid in ("2403.07975","2008.03311","2109.13999","1904.00014","1905.07422","2008.04912"):
            url="https://arxiv.org/pdf/"+aid
            file=dest/(aid+".pdf")
            if not file.exists():
                r=s.get(url,timeout=(15,60))
                r.raise_for_status()
                assert r.content.startswith(b"%PDF")
                file.write_bytes(r.content)
                time.sleep(3)
            print(aid,file.stat().st_size,flush=True)
            sources.append(dict(id=aid,url=url,bytes=file.stat().st_size))
    write(OUT/"literature_sources.json",json.dumps(sources,indent=2))
