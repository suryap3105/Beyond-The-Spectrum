from common import *
import pypdf
with run("reference","extract-public-text","bundled pypdf "+pypdf.__version__):
    dest=ROOT/"runs/tmp/text"
    dest.mkdir(parents=True,exist_ok=True)
    for f in sorted((ROOT/"data/raw/literature").glob("*.pdf")):
        doc=pypdf.PdfReader(f)
        print(f.stem,len(doc.pages))
        for i,page in enumerate(doc.pages,1):
            write(dest/(f.stem+"_"+str(i)+".txt"),page.extract_text(extraction_mode="layout"))
