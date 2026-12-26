"use strict"
const $=id=>document.getElementById(id)
const packet=JSON.parse($('payload').textContent), cases=packet.cases
const slot='spectrum-review-'+packet.id
let notes={},at=0,ep=0,span=null,drag=null,axis=null,storageOK=true
const fields=['family','subtype','reason','limits','confidence','date','knowledge']
const current=()=>cases[at], trace=()=>current().spectra[ep]
const today=()=>{const t=new Date();return new Date(t-t.getTimezoneOffset()*60000).toISOString().slice(0,10)}
function valid(file){
 if(file.packet!==packet.id||file.reviewer!=='Surya'||!file.notes||typeof file.notes!=='object'||Array.isArray(file.notes))return false
 for(const [k,v] of Object.entries(file.notes)){
  const row=cases.find(c=>c.code===k)
  if(!row||!v||!fields.every(f=>typeof v[f]==='string')||!Array.isArray(v.inspected)||
     new Set(v.inspected).size!==v.inspected.length||!v.inspected.every(i=>Number.isInteger(i)&&i>=0&&i<row.spectra.length)||
     typeof v.masked!=='boolean'||typeof v.done!=='boolean'||(v.done&&!complete(v)))return false
 }
 return true
}
try{const file=JSON.parse(localStorage.getItem(slot)||'{}');if(valid(file))notes=file.notes}catch{storageOK=false}
function snapshot(){return {packet:packet.id,reviewer:'Surya',notes}}
function complete(v){return v.inspected.length>0&&['family','reason','limits','confidence','date','knowledge'].every(f=>v[f].trim())}
function refresh(){
 const n=cases.filter(c=>notes[c.code]?.done).length
 $('counter').textContent=n+' of '+cases.length+' recorded · '+cases.reduce((n,c)=>n+c.spectra.length,0)+' traces'
 $('fill').style.width=(100*n/cases.length)+'%'
 $('all').innerHTML=cases.map((c,i)=>'<button data-pos="'+i+'" class="'+(i===at?'active ':'')+(notes[c.code]?.done?'done':notes[c.code]?'partial':'')+'">'+(i+1)+'</button>').join('')
 const row=notes[current().code]
 $('draft').textContent=row?.done?'Recorded':row?'Draft':'Unreviewed'
 $('seenTotal').textContent=(row?.inspected.length||0)+' of '+current().spectra.length+' traces marked as inspected'
 $('seen').checked=!!row?.inspected.includes(ep)
 $('epochs').innerHTML=current().spectra.map((s,i)=>'<button data-epoch="'+i+'" aria-pressed="'+(i===ep)+'">Trace '+(i+1)+' · +'+s.day+' d'+(row?.inspected.includes(i)?' ✓':'')+'</button>').join('')
}
function update(confirmed=false){
 const k=current().code, inspected=new Set(notes[k]?.inspected||[])
 if($('seen').checked)inspected.add(ep);else inspected.delete(ep)
 const v={inspected:[...inspected].sort((a,b)=>a-b),masked:$('masked').checked,done:false}
 for(const f of fields)v[f]=$(f).value
 v.done=Boolean(confirmed&&complete(v))
 v.edited=new Date().toISOString()
 v.display={frame:$('frame').value,redshift:$('red').value,smoothing:$('smooth').value}
 notes[k]=v
 try{localStorage.setItem(slot,JSON.stringify(snapshot()));storageOK=true}catch{storageOK=false}
 $('status').textContent=confirmed&&!v.done?'Mark a trace and complete all required fields. Only subtype and masking are optional.':
   (v.done?(v.inspected.length===current().spectra.length?'Recorded. Save a review file for a durable copy.':'Recorded for marked traces only. Check the remaining traces before finishing.'):storageOK?'Draft saved in this browser.':'Browser storage unavailable. Save a review file.')
 refresh()
}
function go(i){
 if(i<0||i>=cases.length)return
 at=i
 const v=notes[current().code]
 for(const f of fields)$(f).value=v?.[f]??(f==='date'?today():'')
 $('case').value=String(at)
 $('prev').disabled=!at;$('next').disabled=at===cases.length-1
 $('masked').checked=v?.masked||false
 $('status').textContent=storageOK?'':'Save a review file before leaving.'
 $('frame').value='obs';$('lines').value='';$('speed').value='0';$('smooth').value='0'
 setEpoch(0)
}
function setEpoch(i){
 ep=i;span=null
 const t=trace()
 $('red').value=t.z
 $('meta').textContent=t.band+' · '+t.x.length+' samples · '+t.x[0].toFixed(0)+'–'+t.x.at(-1).toFixed(0)+' Å observed · '+t.medium+' · '+t.note
 refresh();plot()
}
$('case').innerHTML=cases.map((c,i)=>'<option value="'+i+'">'+(i+1)+' / '+cases.length+'   ·   '+c.code+'</option>').join('')
$('case').onchange=()=>go(+$('case').value)
$('prev').onclick=()=>go(at-1);$('next').onclick=()=>go(at+1)
$('todo').onclick=()=>{for(let j=1;j<=cases.length;j++){let i=(at+j)%cases.length;if(!notes[cases[i].code]?.done)return go(i)}
 $('status').textContent='All cases recorded. Save your review file.'}
$('all').onclick=e=>{if(e.target.dataset.pos!==undefined)go(+e.target.dataset.pos)}
$('epochs').onclick=e=>{if(e.target.dataset.epoch!==undefined)setEpoch(+e.target.dataset.epoch)}
for(const f of [...fields,'masked','seen'])$(f).oninput=()=>update()
$('record').onclick=()=>update(true)
function download(name,content,type){
 const url=URL.createObjectURL(new Blob([content],{type})),a=document.createElement('a')
 a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),5000)
}
$('backup').onclick=()=>download('Surya-'+packet.id+'.json',JSON.stringify(snapshot(),null,2),'application/json')
$('restore').onchange=async e=>{
 try{
  if(!e.target.files[0])return
  const file=JSON.parse(await e.target.files[0].text())
  if(!valid(file))throw Error()
  if(Object.keys(notes).length&&!confirm('Replace the current drafts with the saved review file?'))return
  notes=file.notes
  try{localStorage.setItem(slot,JSON.stringify(snapshot()))}catch{storageOK=false}
  go(0)
 }catch{$('status').textContent='This file is invalid or belongs to a different packet. No import was made.'}
 finally{e.target.value=''}
}
function quote(v){let s=String(v??'');if(/^\s*[=+\-@]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'}
$('csv').onclick=()=>{
 const rows=[['code','reviewer','recorded','traces','masked',...fields]]
 for(const c of cases){const v=notes[c.code];rows.push([c.code,'Surya',v?.done||false,v?.inspected.map(i=>i+1).join('|'),v?.masked,...fields.map(f=>v?.[f])])}
 download('Surya-'+packet.id+'.csv',rows.map(r=>r.map(quote).join(',')).join('\r\n'),'text/csv')
}
$('download').onclick=()=>download(current().code+'-trace-'+(ep+1)+'.csv','wavelength_A,flux\n'+trace().x.map((x,i)=>x+','+trace().y[i]).join('\n'),'text/csv')
const chart=$('chart')
const refs={H:[4102,4341,4861,6563,12818,18751],He:[4471,5016,5876,6678,7065,10830,20581],
 metals:[3934,3970,5972,6355,7774,8498,8542,8662],host:[3727,4861,4959,5007,6548,6563,6583,6717,6731]}
function plot(){
 const t=trace(), w=chart.clientWidth,h=chart.clientHeight,ctx=chart.getContext('2d'),dpr=window.devicePixelRatio||1
 if(w<100||h<100)return
 chart.width=w*dpr;chart.height=h*dpr;ctx.scale(dpr,dpr)
 const l=64,r=w-12,top=20,bt=h-44
 const z=Math.max(-.02,Math.min(3,+$('red').value||0)),factor=$('frame').value==='obs'?1:1+z
 const x=t.x.map(v=>v/factor), y=t.y,step=+$('smooth').value
 const a=step?y.map((v,i)=>{const row=y.slice(Math.max(0,i-step),i+step+1);return row.reduce((a,b)=>a+b,0)/row.length}):y
 let [lo,hi]=span||[x[0],x.at(-1)]
 let idx=x.map((v,i)=>i).filter(i=>x[i]>=lo&&x[i]<=hi)
 if(idx.length<3){span=null;lo=x[0];hi=x.at(-1);idx=x.map((v,i)=>i)}
 const sorted=idx.map(i=>a[i]).sort((a,b)=>a-b)
 const cut=$('scale').value==='robust'?Math.floor(sorted.length*.01):0
 const floor=sorted[cut],ceil=sorted.at(-cut-1),delta=(ceil-floor)||Math.abs(ceil)||1
 const bottom=floor-delta*.08,range=delta*1.16
 const px=v=>l+(v-lo)/(hi-lo)*(r-l),py=v=>bt-(v-bottom)/range*(bt-top)
 axis={l,r,lo,hi,factor,x,a,idx}
 function line(x1,y1,x2,y2,color){ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke()}
 ctx.font='11px system-ui';ctx.fillStyle='#49606c';ctx.textAlign='right'
 for(let i=0;i<=4;i++){let v=bottom+i*range/4;line(l,py(v),r,py(v),'#dae5e6')
  ctx.fillText(Math.abs(v)<.01||Math.abs(v)>1e4?v.toExponential(1):v.toPrecision(3),l-5,py(v)+4)}
 ctx.textAlign='center'
 let ticks=Math.max(2,Math.floor(w/95))
 for(let i=0;i<=ticks;i++){let v=lo+(hi-lo)*i/ticks;line(px(v),top,px(v),bt,'#edf1f3')
  ctx.fillText(v.toFixed(0),Math.min(w-21,px(v)),bt+17)}
 ctx.fillText(($('frame').value==='obs'?'Observed':'Rest')+' wavelength (Å)',(l+r)/2,h-5)
 ctx.textAlign='left';ctx.fillText('Flux · supplied scale',l,13)
 const beta=Math.min(50000,Math.max(0,+$('speed').value||0))/299792.458
 let guides=[]
 ctx.setLineDash([4,4])
 for(const v of refs[$('lines').value]||[]){
  const loc=v*Math.sqrt((1-beta)/(1+beta))*(1+z)/factor
  if(loc<lo||loc>hi)continue
  line(px(loc),top,px(loc),bt,'#c77226');guides.push(v+' → '+loc.toFixed(1))
 }
 ctx.setLineDash([])
 $('lineKeys').textContent=guides.length?'Reference → displayed Å   '+guides.join('   ·   '):''
 ctx.save();ctx.beginPath();ctx.rect(l,top,r-l,bt-top);ctx.clip()
 ctx.beginPath();ctx.strokeStyle='#00645e';ctx.lineWidth=1.15
 for(let i of idx){if(i===idx[0]||x[i]-x[i-1]>10*t.step/factor)ctx.moveTo(px(x[i]),py(a[i]));else ctx.lineTo(px(x[i]),py(a[i]))}
 ctx.stroke();ctx.restore()
 $('readout').textContent='Move over the trace for wavelength and flux.'
}
function wav(e){const {l,r,lo,hi}=axis;return lo+(hi-lo)*Math.min(1,Math.max(0,(e.offsetX-l)/(r-l)))}
chart.onpointermove=e=>{
 if(!axis)return
 const v=wav(e);let i=axis.idx[0]
 for(const j of axis.idx)if(Math.abs(axis.x[j]-v)<Math.abs(axis.x[i]-v))i=j
 $('readout').textContent=axis.x[i].toFixed(2)+' Å · flux '+axis.a[i].toPrecision(5)+(drag===null?'':' · start '+drag.toFixed(1)+' Å')
}
chart.onpointerdown=e=>{if(axis){chart.setPointerCapture(e.pointerId);drag=wav(e)}}
chart.onpointerup=e=>{if(drag===null)return
 const p=wav(e);if(Math.abs(drag-p)>(axis.hi-axis.lo)*.015){span=[Math.min(drag,p),Math.max(drag,p)];plot()}drag=null}
chart.onpointercancel=()=>{drag=null}
$('zoom').onclick=chart.ondblclick=()=>{span=null;plot()}
for(const k of ['scale','red','speed','smooth','frame','lines'])$(k).oninput=()=>{if(k==='red'||k==='frame')span=null;plot()}
window.addEventListener('resize',plot)
go(0)
