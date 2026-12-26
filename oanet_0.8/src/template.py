"""Fetch the official public MNRAS class into a local-only cache."""
from common import *
import requests
with run("writing","template"):
    target=ROOT/"paper/mnras.cls"
    if not target.exists():
        with requests.Session() as s:
            s.trust_env=False
            for origin in ("https://mirrors.ctan.org","https://ctan.math.illinois.edu","https://mirrors.mit.edu/CTAN"):
                try:
                    source=origin+"/macros/latex/contrib/mnras/mnras.cls"
                    r=s.get(source,timeout=(12,30))
                    r.raise_for_status()
                    if b"ProvidesClass{mnras}" not in r.content:raise ValueError("Not the class file")
                    target.write_bytes(r.content)
                    write("paper/template_source.txt",source)
                    print(source,len(r.content))
                    break
                except (requests.RequestException,ValueError) as exc:
                    print(type(exc).__name__,origin)
            else:raise RuntimeError("Template unavailable")
