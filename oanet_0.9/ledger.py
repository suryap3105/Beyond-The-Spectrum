"""Self-contained, local, searchable evidence index. No classifier scores in this file."""
from pathlib import Path
import html
import pandas as pd
from urllib.parse import urlparse

root=Path(__file__).resolve().parent
results=root/'results'
e=pd.read_csv(results/'targeted_audit.csv',keep_default_na=False)
records=pd.read_csv(results/'records.csv',keep_default_na=False)
extra=pd.read_csv(root/'data/literature.csv',keep_default_na=False).set_index('parent')
def esc(x):
    return html.escape(str(x))
def link(url,label):
    if not url:
        return ''
    assert urlparse(url).scheme=='https'
    return f'<a target="_blank" rel="noreferrer" href="{esc(url)}">{esc(label)} &#8599;</a>'
rows=[]
for n,g in e.groupby('parent'):
    r=g.iloc[0]
    lists=' '.join('R3' if x=='ZTF_R3' else 'ATLAS' for x in g.survey)
    state='dispute' if r.family_conflict else 'multi' if r.multi_group_evidence else 'exact' if r.exact_report else 'gap'
    links=' &nbsp; '.join(x for x in [link(r.TNS,'TNS'),link(r.certificate,'Certificate'),link(r.WISeREP,'WISeREP')] if x)
    note=''
    if n in extra.index:
        t=extra.loc[n]
        note='<p>'+esc(t.finding)+' '+link(t.url,'Reference')+'</p>'
    records_here=records[records.parent==n]
    body=''.join('<tr><td>'+esc(t.kind.replace('_',' '))+' '+esc(t.record_id)+'</td><td>'+esc(t.utc)+'</td><td>'+esc(t.instrument_or_group)+'</td><td>'+esc(t.reported_type)+'</td></tr>' for t in records_here.itertuples())
    idx=esc(str(r.index_ids).replace('|',', '))
    if not body:
        body='<tr><td colspan="4">No numbered web reports or spectrum rows recovered.</td></tr>'
    title='Boundary conflict' if r.cross_boundary else 'Family conflict' if r.family_conflict else 'Multiple groups' if r.multi_group_evidence else 'Matching report' if r.exact_report else 'Report gap'
    rows.append((state!='dispute',state!='gap',n,f"""<details data-state="{state}" data-cohort="{esc(lists)}">
<summary><strong>{esc(n)}</strong><span>{esc(lists)}</span><span>{esc(r.label)}</span><span>{g.max_offset_arcsec.max():.2f}″</span><span class="{state}">{title}</span></summary>
<div class="detail"><div>{links}</div>
<p>Reported types &nbsp; <b>{esc(r.report_types or 'unavailable')}</b> &nbsp; · &nbsp; Public page &nbsp; <b>{esc(r.web_types or 'unavailable')}</b> &nbsp; · &nbsp; Older index &nbsp; <b>{esc(r.index_types or 'unavailable')}</b></p>
<table><thead><tr><th>Record</th><th>UTC</th><th>Instrument or group</th><th>Type</th></tr></thead><tbody>{body}</tbody></table>
<p>Matching historical spectrum IDs &nbsp; {idx or 'None found'}</p>{note}</div></details>"""))
assert len(rows)==137
head="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OANet 0.9 | Spectral evidence</title><style>
*{box-sizing:border-box}body{margin:0;background:#f8f7f4;color:#172f3d;font:16px/1.52 'Segoe UI',sans-serif}main{width:min(1040px,96vw);margin:0 auto;padding:38px 12px}h1{font:normal 42px/1.15 Georgia;margin:10px 0}header p{max-width:810px}header{border-top:4px solid #08766e;padding-top:18px}small{letter-spacing:2px;font-weight:650;color:#00665e}section{display:grid;grid-template-columns:repeat(4,1fr);border-block:1px solid #b5c5c5;margin:25px 0;padding:14px 0;gap:12px}section b{display:block;font:32px Georgia}nav{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:24px 0}input,select{padding:10px;border:1px solid #adc0c5;background:white;font:inherit;color:inherit;border-radius:4px}input{flex:1}summary,.row{display:grid;grid-template-columns:1.2fr 1.1fr 1fr 1fr 1.5fr;gap:8px;padding:13px 16px;align-items:center}summary{cursor:pointer}summary strong:before{content:'+ ';color:#217178}details[open] summary strong:before{content:'− '}details{border-bottom:1px solid #d3dfe1;background:white}summary:hover,details[open] summary{background:#e8f3f2}.row{background:#153746;color:white;font-size:14px}.dispute{color:#a83820;font-weight:650}.gap{color:#8c5200}.multi,.exact,a{color:#006656}.detail{padding:16px 25px;background:#f0f5f4;overflow:auto;font-size:14px}th,td{padding:6px;border-bottom:1px solid #cfdfdf;text-align:left}table{width:100%;border-collapse:collapse}footer{margin:22px 0;color:#425a63;font-size:14px}@media(max-width:680px){section{grid-template-columns:1fr 1fr}summary,.row{font-size:12px;padding:10px 5px;grid-template-columns:1.25fr .95fr 1fr .75fr 1.2fr;gap:3px;overflow-wrap:anywhere}h1{font-size:32px}main{padding-inline:3px}}
</style><main><header><small>OANET 0.9 &nbsp; / &nbsp; EVIDENCE INDEX</small>
<h1>Which labels have supporting records?</h1>
<p>Two lists cover 137 distinct transients. Three appear on both lists. All positions agree within 3 arcsec. A matching report can coexist with an earlier conflicting classification.</p></header>
<section><div><b>137 / 137</b>Position matches</div><div><b>116 / 137</b>Exact report matches</div><div><b>9</b>Ibc boundary conflicts</div><div><b>0</b>Independent adjudications</div></section>
<p>Open a row for dates, instrument names and public records. A conflict takes display priority. Multiple groups means at least two named groups with same-family reports and two listed instruments. Their independence is unknown. A report gap means an exact position-matched report was unavailable in this search.</p>
<nav><input id="q" placeholder="Search by object, type or instrument" aria-label="Find records"><select id="list" aria-label="Cohort"><option value="">Both lists</option><option>ATLAS</option><option>R3</option></select><select id="filter" aria-label="Evidence"><option value="">All evidence</option><option value="dispute">Family conflicts</option><option value="gap">Report gaps</option><option value="multi">Multiple groups</option><option value="exact">Other matches</option></select><output id="count"></output></nav>
<div class="row"><span>Object</span><span>List</span><span>Study type</span><span>Offset</span><span>Evidence</span></div>"""
tail="""<footer>Archive snapshot · 20 December 2026 UTC. TNS times indicate report receipt or spectral observation. WISeREP times indicate spectral observation. Entries across repositories may refer to the same exposure. The index is unblinded and does not constitute a spectral read. Scores and inferred corrections are excluded.</footer></main>
<script>const rows=[...document.querySelectorAll('details')],q=document.querySelector('#q'),l=document.querySelector('#list'),f=document.querySelector('#filter');function update(){let k=0;for(const x of rows){x.hidden=!(x.textContent.toLowerCase().includes(q.value.toLowerCase().trim())&&x.dataset.cohort.includes(l.value)&&(!f.value||x.dataset.state===f.value));if(!x.hidden)k++}document.querySelector('#count').value=k+' objects'}for(const x of [q,l,f])x.addEventListener('input',update); update()</script></html>"""
d=e.drop_duplicates('parent')
assert d.position_ok.all() and d.exact_report.sum()==116 and d.cross_boundary.sum()==9
(root/'output/labels.html').write_text(head+''.join(x[-1] for x in sorted(rows))+tail,encoding='utf8')
