"""Post hoc / exploratory numerical addresses, with interval and dependency checks."""
from pathlib import Path
import json,csv,re,math
from displays import primary,withrow,rows,one
E=Path('evidence')
D=json.loads((E/'diagnostics.json').read_bytes()) if (E/'diagnostics.json').exists() else {}
F=json.loads((E/'fit.json').read_bytes())
def check():
 for src in ['sensitivity','subset']:
  for r in rows(src):
   n,b,tp,rev=map(int,[r['n'],r['ibc'],r['tp'],r['reviews']])
   assert rev==62 and round(float(r['precision'])-tp/rev,9)==0 and abs(float(r['enrichment'])-tp/rev*n/b)<1e-8
   assert int(r['delta'])==tp-int(rows(src)[0]['tp'])
 assert round(62/109*100,1)==56.9 and round(29/37*100,1)==78.4
 assert [F[k]['p'] for k in ['PR','empirical','no_salt','no_arn','no_plateau','no_cool']]==[94,32,64,62,66,62]
 assert 0<=abs(D['rho'])<=1 and sum(D['subset'])==300
 for arm,h in [('no_salt','salt'),('no_arn','arn'),('no_plateau','plateau'),('no_cool','cool')]:
  assert all(h not in v.split('_') for v in F[arm]['features'])
 assert not any(k in F['no_arn']['features'] for k in ('clock_offset','z_gap','cool_gain','cool_excess'))
 assert round(200/713,2)==.28
 print('Revision checks passed for paired panels, capacities and feature dependencies')
def custom(name,i,l,t,ix):
 n=float(t.replace(',',''))
 from trace import locate
 def cell(a,k,src='sensitivity'):
  r=one(src,arm=a)
  ans=locate(r,t,[k])
  assert ans[0]!='???',(a,k,t,i,r.get(k))
  return ans
 def spec(f,field):return f,field,'post hoc / exploratory'
 def format_field(k):
  d=len(t.split('.')[1])if '.' in t else 0
  assert round(float(D[k]),d)==n,(k,n)
  return spec('diagnostics.json',k)
 if name=='Ranking' and n==91:return 'revision_notes.txt','line 8, class convention','group code'
 if name=='revision' and 'Spearman rank' in l:
  if ix in [3,4,5,12]:return format_field({3:'rho',4:'lo',5:'hi',12:'cap200'}[ix])
  if ix in (0,6,7,8,9,10,11):
   return cell('NS50' if ix==6 else 'NS200',{0:'n',6:'tp',7:'tp',8:'reviews',9:'delta',10:'delta_lo',11:'delta_hi'}[ix],'subset')
  return spec('revision_notes.txt','line 4' if n==6 else 'line 5, nested protocol')
 if name=='revisiondetail' and 'We sampled' in l:
  if ix in (2,3,4):return spec('diagnostics.json','subset['+str(ix-2)+']')
  if ix in (0,5,6,7):return cell('NS50',{0:'n',5:'ibc',6:'support',7:'support_ibc'}[ix],'subset')
  return spec('revision_notes.txt','line 5, protocol')
 if name=='revisiondetail' and 'higher setting reached' in l:
  return format_field(['cap200','cap50','warn','median_logzerr'][ix])
 if name=='Ranking' and i==30:
  if ix<9:
   keys=['n','tp','reviews','precision','precision_lo','precision_hi','enrichment','enrichment_lo','enrichment_hi']
   return locate(primary('P0'),t,[keys[ix]])
  if ix in (9,13,14):return cell({9:'empirical',13:'day14',14:'day30'}[ix],'tp')
  if ix in (10,11,12):return spec('revision_notes.txt','line 2, horizons')
  if ix<=20:return locate(withrow('C2'),t,[['n','tp','reviews','enrichment','enrichment_lo','enrichment_hi'][ix-15]])
  return locate(withrow('P0prime' if ix==21 else 'published'),t,['tp'])
 if name=='Ranking' and '6,061' in l:return 'revision_notes.txt','line 1, Figure 6 and Section 5.1','published context only'
 if name=='Ranking' and n==20000:return 'CONFIG.json','bootstrap','paired draws'
 if n in (56.9,78.4):return spec('revision_notes.txt','line 3, capacity / Ibc')
 if name=='findings' and i==21 and n in (6.27,10.91):return cell('PR','enrichment_lo'if n==6.27 else 'enrichment_hi')
 if name=='findings' and i==36 and n in (.3874,4,12):return 'results_testing.json','b.p' if n==.3874 else 'b.delta, b.lower, b.upper','centered test'
 if name=='methods' and '13.7' in l and n==13.7:return 'physics_impl.py','td calculation, 13.7*C*v','implementation'
 if name in ('confirmation','withheld') and 'noteunder' in l and n in (62,109,29,37) and ('maximum recall' in l):
  if name=='withheld':return locate(withrow('C2'),t,['ibc','reviews'])
  if n==29:return locate(one('results_queues',scope='2024',k=25,arm='P0'),t,['ibc'])
  return locate(primary('P0'),t,['ibc','reviews'])
 if name=='guide':return spec('revision_notes.txt','line 4, supplement navigation')
 if name not in ('revision','revisiondetail'):return None
 if name=='revision' and ' & ' in l:
  if 'Rankable Ibc' in l:return spec('revision_notes.txt','line 4')
  pos=[9,10,11,12,13,14,16,17,20,21,22,23].index(i)
  a=rows('sensitivity')[pos]['arm']
  if a.startswith('day'):
   if ix==0:return spec('revision_notes.txt','line 2, horizons')
   ix-=1
  k=['support_ibc','tp','tp_lo','tp_hi','precision','precision_lo','precision_hi','enrichment','enrichment_lo','enrichment_hi','delta','delta_lo','delta_hi'][ix]
  return cell(a,k)
 if 'empirical brightness' in l:return cell('empirical',['tp','delta','delta_lo','delta_hi'][ix])
 if 'rankings using' in l:
  if ix in (3,4):return cell('day14'if ix==3 else 'day30','tp')
  if ix in (7,8,9):return cell('day30',['delta','delta_lo','delta_hi'][ix-7])
  return spec('revision_notes.txt','line 2, horizons')
 if 'On their natural support' in l:
  a=['SP','SPcuts','nested','published'][ix%4]
  if ix<4:return cell(a,'tp')
  return locate(primary(a),t,['tp'])
 if 'Post hoc / exploratory sampler' in l:return spec('revision_notes.txt','line 5, nested design')
 if 'paired resamples' in l or 'period parent resamples' in l:
  if n in (2029,109,62):return locate(primary('P0'),t,['n','ibc','reviews'])
  if n in (25,12,20000):return 'CONFIG.json','primary and bootstrap','fixed design'
  if n==95:return 'conventions.txt','line 3','reporting level'
  if n in (2017,2019,893):return spec('revision_notes.txt','line 2, training')
 if 'Empirical baseline' in l:return spec('fit.json','PR.p' if n==94 else 'empirical.p')
 if 'Ablations' in l:
  k=['no_salt','no_arn','no_plateau','no_cool'][ix]
  assert n==F[k]['p']
  return spec('fit.json',k+'.p')
 if 'Prefixes}' in l:
  for k in ['PR','day14','day30']:
   for f in ['training','available_train','rankable']:
    if F[k][f]==n:return spec('fit.json',k+'.'+f)
  return spec('revision_notes.txt','line 2, horizons')
 if n in (95,):return 'conventions.txt','line 3','reporting'
 if n in (25,12,20000):return 'CONFIG.json','primary, bootstrap','design'
 return spec('revision_notes.txt','line 5, sampler design')

