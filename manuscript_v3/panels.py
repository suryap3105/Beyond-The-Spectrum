from displays import *
def label(k):
 return {'all':'Pooled','pipeline V10 detections':'Later extraction','pipeline ZTF 2024 brokers':'Broker extraction','apparent_hostless':'Apparently hostless','non_sparse':'Non-sparse','PS1_STRM':'PS1-STRM','SDSS_dated':'Dated SDSS','no_distance':'No distance','distance':'Distance','2026':'Jan.--June 2026','sparse=False':'Non-sparse','sparse=True':'Sparse','bands=1':'One band','bands=2':'Two bands'}.get(k,k.replace('year=','').replace('peak_','Peak ').replace('source=','').replace('pipeline=','').replace('V10','Later').replace('core /','Core /').replace('_',' ').capitalize() if k.islower() else k.replace('peak_year=','Peak ').replace('year=','').replace('source=','').replace('pipeline=','').replace('V10','Later').replace('core /','Core /'))
def render():
 lines=[]; p=lines.append
 def start(title,fields,cols):
  p(r'\begin{longtable}{@{\extracolsep{\fill}}'+cols+r'@{}}')
  p(r'\caption{'+title+r'}\\\toprule');p(fields+r'\\\midrule\endfirsthead')
  p(r'\multicolumn{'+str(fields.count('&')+1)+r'}{l}{\textbf{'+title+r' (continued)}}\\\toprule')
  p(fields+r'\\\midrule\endhead')
  p(r'\bottomrule\endfoot')
 def end():p(r'\end{longtable}')
 def add(w,src):p(' & '.join(w)+r'\\ %:'+','.join(dict.fromkeys(r['_file']+'@'+str(r['_line'])for r in src)))
 def single(r,a,scope,k=''):
  return [label(scope),k,N[a],r['n']+'/'+r.get('ibc',r.get('Ibc','')),r['tp']+'/'+r['reviews'],ci(r,'precision'),ci(r,'recall'),ci(r,'enrichment',2,1)]
 def block(r):return [str(int(float(r[i])))for i in ('IIb','peculiar_Ia','other_Ia','other_II')]
 p(r"""These tables reproduce aggregate rows. $N/B$ gives eligible parents and Ibc. $T/q$ gives Ibc found and reviews filled. $K$ is annual capacity before any half-year proration. P and R are precision and recall in percent. E is enrichment. Brackets give the archived 95\% limits. Dashes denote undefined values or an interval absent from the source, never an assumed zero. A season, pipeline or host subgroup restricts a list already formed. It does not receive its own allocation. The same parent can appear in several panels.

Development enrichment used parent resampling. The chronological and withheld analyses used the opposing Wilson construction for the primary estimates. Limits in small strata can be very wide. In paired panels the sign is first method minus reference. The accompanying machine-readable tables retain additional endpoints, resample counts and reciprocal contrasts.""")
 p(r'\begingroup\fontsize{7.3}{8.7}\selectfont\setlength{\tabcolsep}{2pt}\setlength\LTleft{0pt}\setlength\LTright{0pt}')
 head=r'Population & $K$ & Ranker & $N/B$ & $T/q$ & P [95\%] & R [95\%] & E [95\%]'
 def topl(title):start(title,head,'lrlrrrrr')
 topl('Physical objectives on exposed development parents')
 for r in rows('queues'):
  if r['arm']in ['P0prime','P1','P2']:add(single(r,r['arm'],r['season'],r['K']),[r])
 end()
 topl('Host and matched development comparisons')
 dd=defaultdict(dict)
 for r in rows('dev'):
  if r['arm']in N:dd[r['scope'],r['k'],r['arm']][r['metric']]=r
 for (scope,k,a),v in dd.items():
  r=dict(v['tp']);src=[]
  for j in ['tp','reviews','precision','recall','enrichment']:
   src.append(v[j])
   for i,s in zip(['','_lo','_hi'],['value','low','high']):r[j+i]=v[j][s]
  for j in ['tp','reviews']:r[j]=str(int(float(r[j])))
  add(single(r,a,scope,k),src)
 end()
 topl('Rolling-origin development under the common fraction')
 for r in sorted(rows('summary'),key=lambda r:r['scope']):add(single(r,r['arm'],r['scope']),[r])
 end()
 p(r'\normalsize\topic{Chronological confirmation and late host analysis}\fontsize{7.3}{8.7}\selectfont')
 p(r'The seven original methods retain their frozen memberships. All host strata and the two host-feature arms are exploratory. The broker extraction refers to the cleared 2024 population. The year 2026 denotes the first half only. The earlier and later extractions coincide with disjoint periods here.')
 rr=[]
 for r in rows(h):
  a=r['arm'];k=r['k'];sc=r['scope']
  old=rows(c,arm=a,k=k,scope=sc)
  if old:
   for i in ['n','ibc','tp','reviews','fp','IIb','other_Ia','other_II','peculiar_Ia']:assert r[i]==old[0][i],(a,i,sc)
   r=old[0]
  rr.append(r)
 for key,sub in [('25','primary'),('10','lower'),('50','higher')]:
  topl('Chronological queues at the '+sub+' capacity')
  for r in rr:
   if r['k']==key:add(single(r,r['arm'],r['scope'],key),[r])
  end()
 start('Chronological control counts at all capacities',r'Population & $K$ & Ranker & Reviews & FP & IIb & Peculiar Ia & Other Ia & Other II','lrlrrrrrr')
 for r in rr:
  add([label(r['scope']),r['k'],N[r['arm']],r['reviews'],r['fp']]+block(r),[r])
 end()
 p(r'\normalsize\topic{Withheld objects and descriptive breakdowns}\fontsize{7.3}{8.7}\selectfont')
 topl('Withheld lists by peak year and retrieval broker')
 for r in rows(u):add(single(r,r['arm'],r['scope']),[r])
 end()
 start('Withheld control counts from the locked lists',r'Population & Ranker & Reviewed & FP & IIb & Peculiar Ia & Other Ia & Other II','llrrrrrr')
 for r in rows(u):
  cc=[one('contamination',scope=r['scope'],arm=r['arm'],category=y)for y in ['IIb','peculiar_Ia','other_Ia','other_II']]
  add([label(r['scope']),N[r['arm']],r['reviews'],r['fp']]+[y['x'] for y in cc],[r]+cc)
 end()
 p(r'\normalsize\topic{Paired chronological differences}\fontsize{7.3}{8.7}\selectfont')
 p(r'Ordinary paired 95\% intervals are descriptive. The reference is PR throughout these rows. In particular the sign for the nested fit is reversed relative to the primary manuscript test. The underlying aggregate tables also contain the comparisons against Superphot+. Differences in enrichment can be undefined for empty lists.')
 start('Seasonal, pipeline and subgroup differences relative to PR',r'Population & $K$ & Ranker & $N/B$ & $\Delta$ Ibc & $\Delta$ E & $\Delta$ recall (points)','lrlrrrr')
 for f in ['results_paired','paired']:
  for r in rows(f,ref='P0'):
   add([label(r['scope']),r['k'],N[r['arm']],r['n']+'/'+r['ibc'],ci(r,'tp',0,1),ci(r,'enrichment',2,1),ci(r,'recall')],[r])
 end()
 p(r'\normalsize\topic{Post hoc common misses}\fontsize{7.3}{8.7}\selectfont')
 p('The applicable lists differ by cohort. Rates condition on all target events within each row. The smallest groups have limited resolution. The fit bins describe residuals and do not constitute a second decision rule.')
 start('Ibc missed by all three applicable queues',r'Population & Grouping & Category & Missed / Ibc & Fraction in percent [95\%]','lllrr')
 for r in rows('taxonomy',model='missed_by_all',denominator='Ibc in group'):
  g=r['group'].replace('V10','Later').replace('_',' ').replace('%',r'\%').replace('≤',r'$\leq$').replace('≥',r'$\geq$').replace('<','$<$').replace('>','$>$').replace('–','--')
  add([r['cohort'].replace('G7','Withheld'),r['dimension'].replace('_',' '),g,r['x']+'/'+r['n'],ci(dict(r,rate_lo=r['lo'],rate_hi=r['hi']),'rate')],[r])
 end()
 p(r'\endgroup')
 return '\n'.join(lines)+'\n'
if __name__=='__main__':write('panels',render())
