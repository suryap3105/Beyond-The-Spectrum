"""Headless, local smoke tests. Only temporary copies and a fresh browser profile are used."""
from pathlib import Path
import subprocess,sys,uuid
from .resolve import PRIVATE

PREP=r"""
const check=(ok,msg)=>{if(!ok)throw Error(msg)}
"""
READER=r"""
check(Object.keys(notes).length===0,'unexpected responses')
check(!valid({packet:'wrong',notes:{}}),'accepted another packet')
let count=0
for(let j=0;j<cases.length;j++){
 go(j)
 check($('case').value===String(j),'navigation')
 for(let k=0;k<cases[j].spectra.length;k++){
  setEpoch(k)
  check(axis.idx.length>20&&axis.hi>axis.lo,'empty wavelength axis')
  check(chart.width>100,'empty chart')
  count++
 }
}
go(0)
$('frame').value='rest';$('frame').oninput()
$('smooth').value='2';$('smooth').oninput()
$('lines').value='He';$('lines').oninput()
check(axis.factor===1+trace().z,'wrong rest frame')
$('scale').value='full';$('scale').oninput()
span=[axis.lo,axis.lo+(axis.hi-axis.lo)*.5];plot()
check(axis.idx.length<trace().x.length,'failed zoom')
$('zoom').click()
$('record').click()
check(!notes[current().code].done,'blank completed')
$('family').value='Abstain';$('confidence').value='Low'
$('reason').value='AUTOMATED UI TEST ONLY';$('limits').value='SIMULATED'
$('knowledge').value='May recognize case'
$('seen').click()
$('record').click()
check(notes[current().code].done,'recording')
const saved=JSON.parse(JSON.stringify(snapshot()))
check(valid(saved),'reload')
$('next').click()
check(!$('reason').value&&!$('seen').checked,'leaked previous case')
$('prev').click()
check($('reason').value==='AUTOMATED UI TEST ONLY','lost response')
$('reason').value='changed draft';$('reason').oninput()
check(!notes[current().code].done,'unrecorded edit')
localStorage.removeItem(slot)
return count+' traces, recording, restore checks, zoom and navigation'
"""
COMPARE=r"""
check($('work').hidden,'key visible')
$('reveal').click()
check($('list').children.length===52,'wrong number of cases')
for(const item of data.rows){
 let result=view(item)
 check(result.includes(item.item.parent)&&!result.includes('undefined'),'case mismatch '+item.code)
}
for(const [key,total] of [['A',22],['B',30],['OPEN',6],['PROVISIONAL',14],['SUPPORTED',26],['diff',4]]){
 $('filter').value=key;refresh()
 check($('list').children.length===total,'wrong filter '+key)
}
check(exportRows().length===53,'confirmed reviews')
check(exportRows().slice(1).every(r=>r[4]==='Abstain'&&r[8]==='unreported'&&r[9]==='unreported'),'adoption scope')
notes={}
let rejected=false
try{responses({packet:'wrong',reviewer:'Surya',notes:{}})}catch{rejected=true}
check(rejected,'wrong packet allowed')
for(const c of ['A','B']){
 const d=data.rows.find(d=>d.item.set===c)
 let row={done:true,inspected:[0],family:'Abstain',subtype:'',confidence:'Low',reason:'TEST',limits:'SIMULATED',
          date:'2026-12-21',masked:false,knowledge:'May recognize case'}
 const out=responses({packet:data.versions[c],reviewer:'Surya',notes:{[d.code]:row}})
 Object.assign(notes,out.add)
 check(exportRows().some(r=>r[0]===d.item.parent&&r[2].endsWith('/'+d.spectra[0].spec)),'wrong crosswalk')
}
check(exportRows().length===3,'export')
notes={}
$('filter').value=''
$('onlyA').click()
check($('list').children.length===22&&$('reports').hidden&&!data.versions.B,'A-only scope')
check(data.rows.every(d=>d.item.set==='A')&&exportRows().length===23,'supplement disclosed')
return '52 cases, filters, response validation, mapping and A-only scope'
"""


def main():
    base=(Path("tmp/review_surya")/("test_"+uuid.uuid4().hex[:10])).resolve()
    base.mkdir()
    folder=PRIVATE/"1_First_reading"
    paths=[folder/"A_Review.html",folder/"B_Review.html",PRIVATE/"2_After_reading/Compare.html"]
    for idx,f in enumerate(paths):
        script=READER if idx<2 else COMPARE
        browser=Path(sys.argv[1])
        page=base/f.name
        probe=("<script>try{"+PREP+"const msg=(()=>{"+script+"})();"
               "document.body.textContent='PASSED '+msg}catch(e){document.body.textContent='FAIL '+e.message+' '+e.stack}</script>")
        page.write_bytes(f.read_bytes().replace(b"</html>",probe.encode()+b"</html>"))
        command=[str(browser),"--headless","--disable-gpu","--disable-background-networking",
                 "--disable-sync","--no-first-run","--no-default-browser-check","--disable-extensions",
                 "--user-data-dir="+str(base/("profile"+str(idx))),"--window-size=1350,930",
                 "--dump-dom",page.as_uri()]
        r=subprocess.run(command,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=95)
        end=r.stdout.decode("utf8",errors="replace").split("<body>")[-1]
        print(f.name,end[-420:],flush=True)
        if not end.startswith("PASSED "):
            print(r.stderr.decode("utf8",errors="replace")[-240:])
            raise RuntimeError("Browser check failed")

if __name__=="__main__":
    main()
