"""Build a field-level numerical concordance from the immutable aggregate record."""
from displays import *
import re,hashlib,io
from pathlib import Path
import bibliography
E=Path('evidence')
SHA='662e21f58eca911079f4f5587ab2b6d3ce307959'
MAN=json.load(open(E/'manifest.json'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources={p.name:p.read_text(encoding='utf-8-sig').splitlines()for p in E.iterdir()if p.is_file()}
hashes={k:digest(E/k)for k in sources}
files='Ranking analysisnotes inference auditdiscussion methods findings endmatter confirmation withheld registry credits references revision Supplement record protocol panels appendix guide revisiondetail'.split()
P='PROJECT_HISTORY.md'
pool={'p':P,'m':'physics.tex','a':'selection.tex','e':'evaluation.tex','b':'history.tex','l':'limitations.tex','o':'OANet.tex','s':'STAGE1_QUALITY.md','g':'G7_RESULTS.md','t':'GATE_E.md','d':'GATE_S.md','v':'review.txt','f':'E_fit.py','i':'original.md','k':'PREREGISTRATION.md','x':'CONFIG.json','r':'G7_PROTOCOL.md','y':'surfaces.py','z':'conventions.txt','j':'G7_ANALYSIS.md','q':'AB_PREREGISTRATION.md'}
# Each location is constrained to the indicated original evidence panel.
mapping={
 'analysisnotes':[(90,'m53-75 b154-180 a120 a75-90')], 'inference':[(90,'e25-42')], 'auditdiscussion':[(90,'l19-27 a65-72')],
 'Ranking':[(30,'e91-112 e116 g3 v z'),(58,'z'),(66,'x8'),(68,'o46-50 x9'),(76,'a75 p506-540'),(77,'e70 e96 e116'),(78,'g3 s3'),(87,'o51-65 v'),(98,'e73-84'),(105,'e86'),(107,'k i')],
 'methods':[(20,'m2-11'),(28,'y32-55 m13-25'),(35,'m13-25'),(45,'m26-37'),(52,'m37-45'),(57,'m46-52'),(60,'a75-77'),(65,'f45-54 a77-84'),(75,'m53-65'),(77,'m66'),(78,'m67'),(79,'m68'),(80,'m69'),(86,'m53-75'),(90,'b155-180'),(92,'a87-118'),(105,'m130-149'),(119,'a39-53'),(121,'a53-55 p468-498'),(127,'p480-493'),(129,'p151-226 b105-116')],
 'findings':[(3,'a75 e40-48 e70'),(8,'e46'),(10,'e34-38'),(12,'e38-42 x6'),(14,'v4 e94-104'),(17,'e44-66'),(21,'e96-116 v'),(24,'e70 e116'),(33,'v2-3 e70 e116'),(36,'e72 e118'),(38,'e127'),(43,'e129-130 z'),(47,'s3-12'),(54,'e134-136 d53-66'),(57,'s5-13'),(60,'g3-23 e148'),(65,'v'),(74,'l7-22'),(79,'v'),(84,'l23-27'),(86,'l19-26'),(90,'l47-49')],
 'endmatter':[(2,'e150 l48 e70'),(4,'l5'),(6,'o46-50'),(28,'z')],
 'Supplement':[(23,'v z'),(27,'p35-46'),(30,'p49-51'),(33,'p55-64'),(36,'p66-75'),(39,'p83-98'),(43,'p102-116'),(46,'p116-126'),(48,'p126-136'),(50,'p136-150'),(53,'p154-172'),(56,'p174-185'),(59,'p185-199'),(62,'p199-217'),(64,'p216-228'),(68,'p232-264'),(71,'p254-272'),(73,'p264-275 p315-333'),(76,'p286-322'),(79,'p335-347'),(81,'p349-370')],
 'record':[(6,'m88-93'),(7,'m95-99'),(8,'m101-106'),(13,'m110-113'),(15,'m53-75'),(18,'m120-144'),(33,'m131-141'),(36,'m146-150'),(38,'m151-173'),(41,'a1-13'),(43,'a14-37 a75'),(45,'a88-122'),(47,'e43-66'),(49,'p153-230')],
 'protocol':[(9,'a85-88 a75 o53-68'),(11,'a77-85 f14-43'),(13,'t18-29 a108 a122'),(15,'a1-15 a51-54 a75'),(18,'e1-15 p542-569 q18-25'),(20,'e33-41'),(22,'i k'),(25,'k i e70-73 e46'),(27,'i k x'),(32,'d53-77 e135-137'),(34,'r g3-10'),(36,'r g3-10 j')],
 'appendix':[(3,'x8 a75'),(5,'e70 l5'),(7,'s3 g110-117 e133-136'),(10,'e70 e150 a3 a55'),(12,'l48 l7-12'),(21,'e1-15'),(25,'b2-18'),(43,'b62-74 m114-120'),(56,'a57-72'),(59,'m151-164'),(66,'e16-24'),(71,'e25-33')]}
pattern=re.compile(r'(?<![0-9])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+')
def tokens(s):
 return [m.group()for m in pattern.finditer(s)]
def vals(s):
 return [float(a.replace(',',''))for a in tokens(s)]
def body(name,i,l):
 if (name=='Ranking' and i<30)or (name=='Supplement' and i<22):return ''
 if l.startswith((r'\includegraphics',r'\begin{tabular',r'\new',r'\begingroup',r'\endgroup',r'\normalsize\topic',r'\begin{thebibliography}',r'\titlepgskip')):return ''
 l=l.split(' %:')[0]
 l=re.sub(r'\\multicolumn\{\d+\}',r'',l)
 return l
def select(name,i,l,token,ix):
 # Narrow to template constants, source passages, audit extracts or protocol fields.
 n=float(token.replace(',',''))
 from revision_trace import custom
 result=custom(name,i,l,token,ix)
 if result:return result
 if name=='Ranking' and i==30 and ix in (17,18):
  return 'results_testing.json','b.'+('lower'if ix==17 else 'upper'),'paired Ibc'
 if name=='Ranking' and i==30 and ix>=19:
  return locate(withrow('C2'),token,['tp','reviews','precision','precision_lo','precision_hi'],10 if ix>=21 else 1)
 if name=='Ranking' and i==91:return 'CONFIG.json','primary, secondary','prorated budget'
 if name=='methods'and i==25 and n==3:return 'references_v3.json','t23.title','surface family'
 if name=='methods'and i==82 and n==10:return 'physics.tex','line 54, ten visits','word to digit'
 if name=='methods'and i==90 and n==100:return 'references_v3.json','atlas.title','catalog name'
 if name=='findings'and i==3 and n==2029:return 'evaluation.tex','line 70 clearance','parents'
 if name=='findings'and i==17 and n in (1,5,6,8,3,15):
  return locate(one('cv',arm='P0' if n in (1,6,8) else 'SP',k=25,metric='tp'),token,['estimate','lo','hi'],1)
 if name=='findings'and i==43 and n in (3,2,7):
  return locate(one('paired',arm='H2',ref='P0',k=25,scope='pooled'),token,['tp','tp_lo','tp_hi'])
 if name=='findings'and i==43 and n in (32,62):return locate(primary('H2'),token,['tp','reviews'])
 if name=='findings'and i==57 and n==29:return 'G7_PROTOCOL.md','line 7 budget','pooled reviews'
 if name=='findings'and i==54 and n in (5,3,12):
  return locate(one('g7_round_development_paired',scope='pooled',metric='tp',arm='C2-C1'),token,['point','lo','hi'],1)
 if name=='findings'and i==60 and ix>=10:
  return locate(one('g7_round_release_outcomes_paired',metric='tp',arm='C2-published' if ix>=13 else 'C2-P0prime'),token,['point','lo','hi'],1)
 if name=='findings'and i==74 and n in (74,96,88):return 'limitations.tex','line 19, supported and ranked misses','counts'
 if name=='protocol'and i==18 and n==95:return 'AB_PREREGISTRATION.md','line 21, field requirement','acceptance'
 if name=='protocol'and i==25 and ix<=8:return 'original.md','line 19 capacity vectors','design'
 if name=='protocol'and i==13 and ix<3:return 'GATE_E.md','lines 24-26 budgets','design'
 if name=='endmatter'and i==2 and n in (28,37,919):return 'limitations.tex','line 48 historical exposure','counts'
 if name=='endmatter'and i==20:
  for key,code in [('E_CONFIG.json','c4ce66f3a941'),('CONFIG.json','48f225c6e8e1'),('freeze_config.json','6e3ca26fa8be'),('host_dev.dates','79334c0'),('host_dev.dates','16ffdd9'),('g7_round.dates','fe4b15d'),('g7_round.dates','9ff16db')]:
   if any(m.start()<=list(pattern.finditer(l))[ix].start()<m.end() for m in re.finditer(code,l)):return key,code,'identifier'
  return 'conventions.txt','line 3','identifier'
 if name=='references':
  k=re.search(r'bibitem\{(.*?)\}',l)[1];v=json.loads((E/'references_v3.json').read_text())[k]
  fields=[f for f in ('title','year','vol','pages','doi') if token in tokens(str(v[f]))]
  return 'references_v3.json',k+'.'+','.join(fields),'verified metadata'
 if name=='credits':return 'facilities.json',list(json.load(open(E/'facilities.json')))[(i-1)//2],'provider wording'
 if name=='protocol' and l.startswith(r'\topic'):
  return ('tail_physical' if i==4 or (i==17 and n==22) else 'g7_round' if i==31 else 'host_dev')+'.dates','commit date column','record date'
 if name=='record'and 23<=i<=33 and n!=35:return 'physics.tex','line '+str(i+108)+' policy counts','archived counts'
 if name=='findings' and i==74 and n in [28,38,73.7,58.0,85.0,18,19,94.7,75.4,99.1]:
  r=one(t,cohort='Pooled',model='missed_by_all',dimension='label'if n in [28,38,73.7,58.0,85.0]else 'bands',group='SN Ib' if n in [28,38,73.7,58.0,85.0]else '1',denominator='Ibc in group')
  return locate(r,token,['x','n','rate','lo','hi'])
 if name in ('Ranking','findings')and i in ([30]if name=='Ranking'else [21]):
  if n in [4.68,3.49,5.90]:
   return locate(primary('P0'),token,['precision','precision_lo','precision_hi'],10)
  if n in [5.37,4.47,6.44]:return locate(one('results_population',scope='pooled'),token,['prevalence','low','high'])
  if n in [46.8,34.9,59.,26.6,19.2,35.6,8.71,5.05,13.93,29,62,109,2029]and not (name=='Ranking'and ix>16):
   return locate(primary('P0'),token,['n','ibc','reviews','tp','precision','precision_lo','precision_hi','recall','recall_lo','recall_hi','enrichment','enrichment_lo','enrichment_hi'])
 if name=='findings'and i==38 and n in [19.3,11.1,31.3,34.6,23.2,48.2]:
  return locate(one(c,k=25,arm='P0',scope='sparse' if n in [19.3,11.1,31.3]else 'non_sparse'),token,['recall','recall_lo','recall_hi'])
 if name=='findings'and i==14 and n in [15,25,20,29,62]:
  return locate(primary({15:'SP',25:'nested',20:'SPcuts',29:'published',62:'SP'}[n]),token,['tp','reviews'])
 if name=='methods'and i in (77,78,79,80)and '.' in token:
  r=one('precision_validation',fit='original',mode='fixed' if ix==(1 if i==77 else 0)else 'free',model=['salt','arn','plateau','cool'][i-77],variable=['colour','td','tp','width'][i-77])
  if r:return locate(r,token,['MedAE'])
 if name=='methods'and token in ['0.0166','0.0038','0.0299']:
  return locate(one('paired_pauc',arm='P1',reference='P0prime'),token,['pauc_difference','pauc_difference_lo','pauc_difference_hi'])
 if name=='panels':
  if token in ('25','50','10','62','125'):return 'CONFIG.json','primary, secondary','budgets'
  return 'conventions.txt','lines 2-4','table headings'
 if name=='findings'and i==33 and n in [4.899,3.478,8.34]:return 'review.txt','line 2' if n==4.899 else 'line 3','review sensitivity'
 if name=='findings'and i==33 and n in (29,452,62,1218,18,359,25,12):
  q='2024'if n in (29,452,25)else '2025' if n in (62,1218) else '2026'
  return locate(one(c,k=25,arm='P0',scope=q),token,['reviews','ibc','n'])
 if name=='findings'and i==36 and n in [.3874,4,12]:return 'results_testing.json','b.p' if n==.3874 else 'b.delta, b.lower, b.upper','centered test'
 if name=='findings'and i==21 and n==5.0472:return 'results_testing.json','a.lower','round to 4 decimals'
 if name=='methods'and i==28 and token=='0.4':return 'surfaces.py','line 54 chrom','magnitude-law coefficient'
 if name=='protocol' and i==32 and n in [33,25,26,14,37,11]:
  return locate(one('summary',arm='C1',scope='year='+str({33:2021,25:2022,26:2023,14:2024,37:2025,11:2026}[n])),token,['reviews'])
 if n==95:return 'conventions.txt','line 3','reporting level'
 if name in ['registry','withheld','confirmation']:
  spec={'registry':'l35-49','withheld':'g3-21','confirmation':'e69-116'}[name]
 else:spec=next((v for j,v in mapping[name] if i<=j),'z')
 topic=set(re.findall('[a-z]{4,}',l.lower()))
 allv=set(vals(l));matches=[]
 for v in spec.split():
  src=pool[v[0]];bounds=v[1:].split('-')if len(v)>1 else []
  beg=int(bounds[0]) if bounds else 1;end=int(bounds[-1]) if bounds else len(sources[src])
  for r,s in enumerate(sources[src][beg-1:end],beg):
   if src==P and s.startswith(('#','[','<')):continue
   w=vals(s)
   if n not in w:continue
   q=len(topic.intersection(re.findall('[a-z]{4,}',s.lower())))+len(allv.intersection(w))*1.8
   matches.append((q,src,r,w.index(n)+1))
 if matches:
  _,src,r,k=max(matches);return src,f'line {r}, numeric field {k}','source passage'
 if n in (0,1,2,3,4,5,6,10,12,23,100,256):return 'conventions.txt','lines 1-3','mathematical or name constant'
 if n in (25,50,62,125,2029):return 'conventions.txt','line 4','budget'
 return '???',spec,'UNRESOLVED'
def locate(r,tok,fields,mult=None):
 n=float(tok.replace(',',''));d=0 if '.'not in tok else len(tok.split('.')[1])
 for k in fields:
  if k not in r or r[k]=='':continue
  scale=mult or (100 if k.startswith(('precision','recall','prevalence','rate'))or k in ('lo','hi','low','high')else 1)
  v=float(r[k])
  if n==abs(float(f'{v*scale:.{d}f}')):return r['_file'],f"row {r['_line']}.{k}",f'x{scale}, {d} decimals'
 return '???',str((r['_file'],r['_line'],fields)),'UNRESOLVED'
def gen(name,i,l):
 text=body(name,i,l)
 ts=tokens(text)
 if not ts:return []
 if name=='panels' and ' %:'in l:
  tag=l.split(' %:')[1].split(',')
  rs=[rows(k.split('@')[0][:-4])[int(k.split('@')[1])-2]for k in tag]
  cells=text.split('&')
  r=rs[0]; f=r['_file']
  if f=='taxonomy.csv':cols='cohort dimension group x/n rate'.split()
  elif f=='g7_round_release_outcomes_summary.csv' and len(tag)>1:cols='scope arm reviews fp IIb peculiar_Ia other_Ia other_II'.split()
  elif len(cells)==9:cols='scope k arm reviews fp IIb peculiar_Ia other_Ia other_II'.split()
  elif len(cells)==7:cols='scope k arm n/ibc tp enrichment recall'.split()
  else:cols='scope k arm n/ibc tp/reviews precision recall enrichment'.split()
  assert len(cells)==len(cols)
  out=[]
  for col,cell in zip(cols,cells):
   for j,num in enumerate(tokens(cell)):
    column=col.split('/')[min(j,len(col.split('/'))-1)]
    if column=='k' and r.get('K'):column='K'
    if column=='scope'and 'season'in r:column='season'
    if column=='ibc'and 'Ibc'in r:column='Ibc'
    row=r
    if col in ('scope','season','dimension','group','cohort','arm'):mode='label'
    elif f=='dev.csv' and column in ['tp','reviews','precision','recall','enrichment']:
     row=next(x for x in rs if x['metric']==column);column=['value','low','high'][j if '/'not in col else 0];mode='development aggregate'
    elif col in ['IIb','other_Ia','other_II','peculiar_Ia'] and len(rs)>1:
     row=next(x for x in rs if x.get('category')==col);column='x';mode='contaminant count'
    else:
     if '/'not in col and j:column=['rate','lo','hi'][j]if col=='rate'else col+['','_lo','_hi'][j]
     mode='table projection'
    if mode!='label':
     m=100 if col in ['rate','precision','recall'] else 1
     assert row[column]!=''and abs(abs(float(row[column])*m)-float(num))<=.50001*10**(-(len(num.split('.')[1])if '.'in num else 0)),(name,i,col,column,num,row.get(column))
     mode+=f' x{m}'
    out.append((num,row['_file'],f"row {row['_line']}.{column}",mode))
  return out
 if name in ('confirmation','withheld')and ' & 'in l and not l.startswith(('Ranker','Set')):
  a=l.split(' & ')[0]
  if name=='withheld':r=withrow(next(x for x in ['C2','P0prime','published'] if N[x]==a))
  elif a in list(N.values()):r=primary(next(x for x in order if N[x]==a))
  else:r=one(c,k=25,scope=a[-4:],arm='P0')
  keys='tp reviews fp precision precision_lo precision_hi recall recall_lo recall_hi enrichment enrichment_lo enrichment_hi'.split()
  if a[-4:].isdigit():keys.insert(0,'scope')
  assert len(keys)==len(ts)
  return [(q,*locate(r,q,[k]))for q,k in zip(ts,keys)]
 if name=='registry'and l.startswith(('Confirmation','Withheld')):
  a=l.split(' & ')[1];arm=next(x for x in ('P0','C2','published','nested')if N[x]==a)
  out=[];jj='Confirmation'if l.startswith('Confirmation')else 'G7'
  for z in ['registry_only','other_covered','unknown']:
   r=one('registry_recall',cohort=jj,model=arm,exposure=z)
   if int(r['n']):
    for k in ('x','n','lo','hi'):
     q=ts[len(out)];out.append((q,*locate(r,q,[k])))
  if jj=='Confirmation':
   for k in ['minimum','maximum']:
    q=ts[len(out)];out.append((q,*locate(one('registry_bounds',model=arm,exposure='registry_only'),q,[k],100)))
  assert len(out)==len(ts)
  return out
 return [(q,*select(name,i,text,q,j))for j,q in enumerate(ts)]
def trace():
 doc=io.StringIO(newline='');w=csv.writer(doc,lineterminator='\n')
 w.writerow(['element','source_line','occurrence','number','context','evidence','field','presentation','sha256','project_source','evidence_commit'])
 def put(f,i,j,v,s,key,field,mode):
  if key=='???':print(f,i,j,v,field)
  if f.endswith('.tex'):
   txt=body(f[:-4],i,s)
   match=list(pattern.finditer(txt))[j-1]
   left=txt[:match.start()]
   if re.search(r'(?<![-\w])-$',left)or left.endswith(r'\ensuremath{-}'):v='-'+v
   elif left.endswith('+'):v='+'+v
   s=txt[max(0,match.start()-48):match.end()+50]
  w.writerow([f,i,j,v,s,key,field,mode,hashes.get(key),MAN.get(key,[key])[0],SHA])
 for name in files:
  for i,line in enumerate(Path(name+'.tex').read_text(encoding='utf8').splitlines(),1):
   q=gen(name,i,line)
   assert [v[0] for v in q]==tokens(body(name,i,line)),(name,i)
   for j,(v,key,field,mode) in enumerate(q,1):put(name+'.tex',i,j,v,line,key,field,mode)
 for i,(f,a,key,r,k,v,e)in enumerate(figdata(),2):
  put('figures/'+f+'.pdf',i,1,v,a+' '+e,key,f'row {r}.{k}','stored plot value')
  if f=='paired':
   d=2 if 'season' in e else 0
   put('figures/'+f+'.pdf',i,2,f'{float(v):.{d}f}',a+' '+e,key,f'row {r}.{k}','printed estimate or limit')
  if f=='misses'and k=='x':
   for j,x in enumerate(tokens(a),2):put('figures/misses.pdf',i,j,x,a,key,f'row {r}.group','bin label')
 for f,vs,key,line in [('capacity',[25,62,125],'conventions.txt',4),('misses',[0,.5,1],'conventions.txt',3)]:
  for j,v in enumerate(vs,1):put('figures/'+f+'.pdf','axis',j,v,'axis or panel label',key,'line '+str(line),'display convention')
 return doc.getvalue()
if __name__=='__main__':Path('number_trace.csv').write_bytes(trace().encode('utf8'))
