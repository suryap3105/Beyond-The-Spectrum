"""Trace working-draft citations and label additional contextual preprints."""
from common import *
import re,html,requests,pandas as pd
sources={
"1904.00014":("RAPID","Early classification as the light curve evolves. Fig. 7 uses simulation."),
"1905.07422":("Photometric Classification","Equation 1 gives the logistic, plateau and decay mean. OANet proposes weighted least squares, a different inference procedure."),
"2008.03311":("ALeRCE","Hierarchical light-curve classifier. Fig. 7 includes split-specific summaries."),
"2008.04912":("Superphot","Parametric classification of PS1 supernovae. Fig. 6 supplies the integer cells."),
"2109.13999":("ParSNIP","Representation learning with an observation model. Fig. 14 is a simulated benchmark."),
"2403.07975":("Superphot+","Fitting and classification on ZTF. Integer cells in figs. 6 and 15. The draft only quotes fig. 6."),
"2009.01242":("Bright Transient Survey","BTS survey and statistical sample design. Our raw export and selections are different."),
"2602.13036":("noise augmentation","Townsend et al. Fig. 11c,d. Five random splits, train and test with augmentation, probability threshold 0.7. Ibc diagonal means 0.78 and 0.65, standard deviations 0.04 and 0.03, respectively. No recoverable paired 95% intervals."),
"2606.22879":("Domain Stability","Garg studies Type Ia generalization across surveys. No Ibc estimand in the abstract."),
"2607.00228":("Multimodality","Shah et al. ORACLE-2 combines images, metadata and photometry. Multiclass macro F1 in the abstract is not Ibc AP."),
"2112.10766":("host galaxy","Garretson et al. photometric classification and host association. Fig. 1 and surrounding text concern different classes and cuts.")}
def check():
    cache=ROOT/"data/raw/literature"
    citing=set(re.findall(r"arxiv.org/abs/([0-9.]+)",Path("paper/historical.tex").read_text(encoding="utf8")))
    assert citing<=set(sources)
    rows=[]
    with requests.Session() as web:
        web.trust_env=False
        for key,(test,why) in sources.items():
            file=cache/(key+".html")
            url="https://arxiv.org/abs/"+key
            if not file.exists() and "--download" in sys.argv:
                try:
                    r=web.get(url,timeout=(10,25))
                    r.raise_for_status()
                    if "arXiv:"+key in r.text or key in r.text:file.write_bytes(r.content)
                except requests.RequestException as error:print(key,type(error).__name__,flush=True)
                time.sleep(3.1)
            title=""
            if file.exists():
                match=re.search(r"<title>(.*?)</title>",file.read_text(encoding="utf8"),re.S)
                if match:title=html.unescape(" ".join(match[1].split()))
            resolved=test.lower() in title.lower()
            path=cache/(key+".pdf")
            method="arXiv title match" if resolved else "cached source PDF checked" if path.exists() else "web check only"
            rows.append(dict(id=key,url=url,cited=key in citing,title=title,method=method,evidence=why))
    table=pd.DataFrame(rows)
    save(table,"source_checks.csv")
    print(table[["id","cited","method"]].to_string(index=False))
    table["paper"]=["["+r.id+"]("+r.url+")" for r in table.itertuples()]
    write("paper/CITATIONS.md",f"""# Citation audit | Surya

Each manuscript source was inspected for the specific claim described below. The retrieval column shows the local automated check. A title match alone cannot verify the scientific inference. The [source table](../results/source_checks.csv) retains identifiers and retrieval details.

{md(table[table.cited][["paper","method","evidence"]])}

## Additional context outside the manuscript

{md(table[~table.cited][["paper","method","evidence"]])}

The recent papers are identified by preprint and no peer-review status is inferred. Source-only values are transcriptions, excluded from performance inference. In Townsend et al. the two diagonal entries refer to row and column normalization respectively. These are means and standard deviations across splits. They cannot supply paired object intervals. The principal comparison with integer-count intervals is [here](../results/literature.md). No cross-study league table is justified.
""")
if __name__=="__main__":
    with run("reference","arxiv-citation-audit"):
        check()
