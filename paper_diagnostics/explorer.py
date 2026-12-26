"""Offline score explorer. No object IDs, outcome lookup or libraries loaded in the browser."""
from pathlib import Path
import csv,json
P=Path(__file__).resolve().parent
counts=[[0,0]]
for r in csv.DictReader((P/'curve_counts.csv').open()):
    if r['population']=='all':counts.append([int(r['tp']),int(r['fp'])])
assert counts[-1]==[81,1383] and next(x for x in counts if x[0]>=50)==[50,288]
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PHASE-ZTF | What can a threshold change?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f4ef;color:#15293a;font:16px/1.5 system-ui,sans-serif}main{max-width:1080px;padding:4% 5%;margin:auto}h1,h2,p{margin:0 0 .7em}h1{font:500 clamp(28px,4vw,46px)/1.1 Georgia,serif;letter-spacing:-.02em}h2{font-size:20px}small{letter-spacing:.12em;color:#006b62;font-weight:700;font-size:12px}.note{color:#476170;font-size:14px}section{background:white;border:1px solid #d4dcd9;padding:22px;border-radius:9px;margin:16px 0}button{padding:10px 14px;border:1px solid #739894;border-radius:6px;background:#fff;color:#00554d;font-weight:600;cursor:pointer;margin:0 5px 7px 0}button[aria-pressed=true]{background:#095d59;color:#fff}input{width:100%;accent-color:#096f67;margin:14px auto;cursor:pointer}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;border-top:1px solid #d4dcd9;padding:12px 0 0;margin-top:10px}.stats span{color:#476170;font-size:13px}.stats b{display:block;color:#15293a;font-size:clamp(20px,3vw,30px);font-variant-numeric:tabular-nums}svg{width:100%;display:block;max-height:420px}svg text{font:14px system-ui,sans-serif;fill:#496171}.flex{display:flex;justify-content:space-between;gap:12px}#answer{background:#e8f4ef;padding:11px;margin:7px 0}a{color:#056961}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:15px}td,th{padding:8px 5px;border-bottom:1px solid #d4dcd9;text-align:right}td:first-child,th:first-child{text-align:left}th{font-size:13px} @media(max-width:650px){section{padding:12px}.stats{grid-template-columns:repeat(2,1fr)}main{padding:18px 10px}table{font-size:13px}svg text{font-size:18px}}
</style><main>
<small>PHASE-ZTF &nbsp; / &nbsp; DEVELOPMENT DATA &nbsp; / &nbsp; 17 DEC 2026</small>
<h1>What can a threshold change?</h1>
<p>Of 1,493 sparse supernovae, 83 were Ibc. Select more objects for follow-up and see how quickly other supernovae enter the queue.</p>
<section><h2>One score ranking across five folds</h2>
<p class="note">These are retrospective cut points. The frozen system used separate cutoffs for each fold and recovered 9 Ibc with 12 false calls. Its operating point can lie off the pooled curve.</p>
<div id="buttons"><button data-key="21">Top 21</button><button data-key="2%">2% FPR limit</button><button data-key="4%">4% FPR limit</button><button data-key="60%">Reach 60% recall</button></div>
<div class="stats" aria-live="polite"><span>Ibc recovered<b id="tp"></b></span><span>False calls<b id="fp"></b></span><span>Enrolled recall<b id="rec"></b></span><span>Raw precision<b id="ppv"></b></span></div>
<svg viewBox="0 0 740 340" role="img" aria-label="Pooled Ibc recovery against false calls. The target is at least 50 Ibc."><g id="grid"></g>
<path id="trace" stroke="#007c70" fill="none" stroke-width="3"/><circle id="active" r="7" stroke="white" stroke-width="2" fill="#c94a21"/>
<text x="58" y="19">Ibc recovered</text><text x="380" y="333" text-anchor="middle">False calls in the queue</text></svg>
<div class="flex"><label for="budget">Number selected</label><b id="cost"></b></div><input id="budget" type="range" min="0" value="0" step="1">
<div id="answer"></div>
<p class="note" id="rates"></p>
<p class="note">The chart shows the first 420 false calls, with the slider limited to that window. The dotted horizontal line marks 50 of 83 Ibc. The short vertical line marks the 32 false calls allowed at exactly 50 recoveries under 70% standardized precision. It is a reference point, not a fixed cap at every recall.</p>
</section>
<section><h2>Hold the objects fixed and change the evidence</h2>
<p>Separate diagnostic on 3,084 well-sampled objects including 130 Ibc. The same model saw three versions of each history.</p>
<table><thead><tr><th>Data shown</th><th>Ibc found</th><th>False calls</th><th>Avg. precision</th><th>Macro F1</th></tr></thead><tbody>
<tr><td>First seven</td><td>7</td><td>6</td><td>.190</td><td>.410</td></tr><tr><td>Seven spread out</td><td>11</td><td>35</td><td>.229</td><td>.619</td></tr><tr><td>Full history</td><td>34</td><td>31</td><td>.429</td><td>.725</td></tr></tbody></table>
<p class="note">The spread selection knows the future length of each light curve. It preserves the first measurement and g/r counts. It is a diagnostic of time coverage, unsuitable for scheduling actual visits.</p></section>
<p class="note">All results use earlier development objects. The two samples answer different questions. No V11 forecast or outcome is included.</p></main>
<script>
const points=COUNTS.filter(p=>p[1]<=420);
const get=id=>document.getElementById(id), put=(id,v)=>get(id).textContent=v;
const X=f=>58+f*650/420,Y=t=>284-t*3.05,pct=v=>Number.isFinite(v)?(100*v).toFixed(1)+'%':'undefined';
let lines='';
for(const y of [0,10,20,30,40,50,60,70,80])lines+='<path d="M58 '+Y(y)+'h650" stroke="'+(y==50?'#c94a21':'#dee5e4')+'" stroke-dasharray="'+(y==50?'6 4':'none')+'"/><text x="46" y="'+(Y(y)+5)+'" text-anchor="end">'+y+'</text>';
for(const x of [0,100,200,300,400])lines+='<text x="'+X(x)+'" y="307" text-anchor="middle">'+x+'</text>';
get('grid').innerHTML=lines+'<path stroke="#c94a21" stroke-dasharray="4 4" d="M'+X(32)+' '+Y(50)+'V284"/><circle cx="'+X(32)+'" cy="'+Y(50)+'" r="4" fill="#c94a21"/>';
get('trace').setAttribute('d',points.map(([t,f],i)=>(i?'L':'M')+X(f)+' '+Y(t)).join(' '));
const range=get('budget'); range.max=points.length-1;
const atLimit=cap=>{let idx=0;points.forEach(([t,f],i)=>{if(f/1383<=cap&&t>points[idx][0])idx=i});return idx};
const presets={'21':points.findIndex(([t,f])=>t+f>=21),'2%':atLimit(.02),'4%':atLimit(.04),'60%':points.findIndex(([t])=>t>=50)};
function draw(i){
 range.value=i;const [t,f]=points[i],r=t/83,rate=f/1410,pr=.083*r/(.083*r+.917*rate);
 put('tp',t+' / 83');put('fp',f);put('rec',pct(r));put('ppv',pct(t/(t+f)));put('cost',t+f);
 get('active').setAttribute('cx',X(f));get('active').setAttribute('cy',Y(t));
 put('answer',t>=50?'This selection reaches the recall target with '+f+' false calls. At exactly 50 recoveries the standardized precision goal allows 32.':'This selection falls '+(50-t)+' Ibc short of the 60% recall target.');
 put('rates','Among 1,383 scored non-Ibc objects, the false-positive rate is '+pct(f/1383)+'. Among all 1,410 non-Ibc objects, it is '+pct(rate)+'. Standardized precision at 8.3% prevalence is '+pct(pr)+'.');
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',presets[b.dataset.key]===i));
}
range.oninput=()=>draw(+range.value);document.querySelectorAll('button').forEach(b=>b.onclick=()=>draw(presets[b.dataset.key]));draw(presets['60%']);
</script></html>"""
(P/'explorer.html').write_text(page.replace('COUNTS',json.dumps(counts,separators=(',',':'))),encoding='utf-8')
