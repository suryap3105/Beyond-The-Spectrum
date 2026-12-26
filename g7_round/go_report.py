"""Format committed result tables and check reported arithmetic, never load outcomes by ID or predict."""
from go_common import *
import csv,math
from statistics import NormalDist
arms=['C2','P0prime','published']
names=dict(C2='C2',P0prime='P0′',published='Pretrained Superphot+')
def rows(name):
    with (B/(name+'.csv')).open(encoding='utf-8',newline='') as file:return list(csv.DictReader(file))
def bounds(x,n,z=.95):
    if not n:return None
    t=NormalDist().inv_cdf((1+z)/2)**2
    c=(2*x+t)/(2*(n+t))
    r=math.sqrt(t*(t+4*x*(n-x)/n))/(2*(n+t))
    return (x/n,max(0,c-r),min(1,c+r))
def metric(row,key,mult=100,digits=2):
    prefix=key+'_' if key!='point' else ''
    if not row[key]:return '—'
    v,a,b=[float(row[k])*mult for k in [key,prefix+'lo',prefix+'hi']]
    return f'{v:.{digits}f} [{a:.{digits}f}, {b:.{digits}f}]'
def inv(x,n):
    return f'{x}/{n}, '+('%.2f [%.2f, %.2f]'%tuple(100*i for i in interval(x,n)))
def main():
    commit_file('go_report.py')
    r=verify(B)
    check=read(Q/'queue_verification.json')
    assert check['queue_commit']==r['queue_commit'] and check['receipt']==sha(W/'receipt.json')
    stats=rows('summary')
    pooled={x['arm']:x for x in stats if x['scope']=='pooled'}
    assert list(pooled)==arms
    for x in stats:
        n,b,k,t,fp=[int(x[key]) for key in ('n','ibc','reviews','tp','fp')]
        assert t+fp==k and 0<=t<=min(b,k) and b<=n
        for num,den,key in [(b,n,'prevalence'),(t,k,'precision'),(t,b,'recall')]:
            if den:
                for z,key2 in zip(bounds(num,den),[key,key+'_lo',key+'_hi']):assert abs(z-float(x[key2]))<1e-10
        if b and k:
            pr=bounds(t,k,.975);base=bounds(b,n,.975)
            for z,key in zip([pr[0]/base[0],pr[1]/base[2],pr[2]/base[1]],['enrichment','enrichment_lo','enrichment_hi']):
                assert abs(float(x[key])-z)<1e-10
    for a in arms:
        assert int(pooled[a]['reviews'])==check['counts'][a]
        for key in ['peak_year','source']:
            for metric_name in ('n','ibc','tp','fp','reviews'):
                assert sum(int(x[metric_name]) for x in stats if x['arm']==a and x['scope'].startswith(key+'='))==int(pooled[a][metric_name])
    pairs=rows('paired')
    for x in pairs:
        if x['arm'].startswith('C2-'):
            k=x['metric']
            assert abs(float(x['point'])-(float(pooled['C2'][k])-float(pooled[x['arm'][3:]][k])))<1e-9
        assert int(x['valid'])<=int(x['draws'])==20000
    for x in rows('overlap'):
        if x['membership']=='both':
            ref=x['comparator']
            y={v['membership']:int(v['ibc']) for v in rows('overlap') if v['comparator']==ref}
            assert sum(y.values())==37 and y['both']+y['C2_only']==int(pooled['C2']['tp'])
            assert y['both']+y['comparator_only']==int(pooled[ref]['tp'])
    which=r['interpretation']
    text=code('G7_GO.md')
    if which in ['A','B','C']:
        conclusion=text.split('### '+which+' ·')[1].split('\n\n',1)[1].split('\n\n###')[0].strip()
    else:conclusion='No reviews. The primary result is undefined.'
    main=pooled['C2']
    h=read(Q/'hosts/receipt.json')
    out=[]
    def line(t=''):out.append(t)
    def table(header,data):
        line('| '+' | '.join(header)+' |')
        line('|'+('---|'*len(header)))
        for fields in data:line('| '+' | '.join(map(str,fields))+' |')
        line()
    line('# G7 · controlled evaluation of the frozen C2 queue\n')
    line(f"**C2 recovered {metric(main,'precision',10)} Ibc per ten reviews**, {main['tp']} of {main['reviews']}. Enrichment was {metric(main,'enrichment',1)}× over a base rate of {metric(main,'prevalence')}% ({main['ibc']}/{main['n']}). Enrichment depends on prevalence. Brackets are nominal 95% intervals.\n")
    line(conclusion+'\n')
    line('## Frozen queues\n')
    table(['Model','Ibc / reviewed','Controls','Precision %','Recall % of 37','Enrichment ×'],[[names[k],x['tp']+'/'+x['reviews'],x['fp'],metric(x,'precision'),metric(x,'recall'),metric(x,'enrichment',1)] for k,x in pooled.items()])
    line('The primary criterion is a lower bound strictly greater than 3×. The 5× criterion is secondary. Rates use Wilson limits. Enrichment divides precision by prevalence and combines opposing 97.5% Wilson endpoints. Review counts, subgroup sizes, identity checks, thresholds and job counts are fixed inventories.\n')
    line('## Descriptive paired comparisons\n')
    table(['Contrast','Quantity','Difference [95% CI]','Valid / 20,000'],[[x['arm'].replace('P0prime','P0′').replace('published','Superphot+'),x['metric']+(' (pp)' if x['metric'] in ('precision','recall') else ''),metric(x,'point',100 if x['metric'] in ('precision','recall') else 1),x['valid']] for x in pairs if x['arm'].startswith('C2-')])
    line('Paired intervals use 20,000 common pooled parent bootstrap draws with replacement, PCG64 seed 1472026, reranking fixed scores at 29 with whole ties. Ties may leave slots vacant. These are descriptive, conditional on the cohort and frozen systems. No further model calls were made.\n')
    table(['Against','Included by','Parents','Ibc / 37','Share of Ibc %'],[[names[x['comparator']],x['membership'],x['parents'],x['ibc'],metric(x,'ibc_share')] for x in rows('overlap')])
    line('## Misses and contamination\n')
    table(['Model','Reason','Ibc lost / 37','Share of Ibc %'],[[names[x['arm']],x['reason'],x['x'],metric(x,'fraction')] for x in rows('misses') if x['scope']=='pooled'])
    table(['Model','Control group','Reviewed / eligible','Share of reviewed controls %'],[[names[x['arm']],x['category'],x['x']+'/'+x['eligible'],metric(x,'fraction')] for x in rows('contamination') if x['scope']=='pooled' and x['category']!='Ibc'])
    line('The historical mapping includes 91T in other Ia. [Original subtype counts and selection intervals](release/outcomes/types.csv).\n')
    line('## Descriptive splits of the pooled queues\n')
    table(['Stratum','Arm','Ibc / n','TP / reviews','Precision %','Recall %','Enrichment ×'],[[x['scope'],names[x['arm']],x['ibc']+'/'+x['n'],x['tp']+'/'+x['reviews'],metric(x,'precision'),metric(x,'recall'),metric(x,'enrichment',1)] for x in stats if x['scope']!='pooled'])
    line('No seasonal allocation, pipeline-specific reranking or replacement. Undefined denominators are shown as a dash. Peak year and broker splits overlap.\n')
    line('## Blind inputs, selection and limitations\n')
    line('The [first blind quality pass](STAGE1_QUALITY.md) retained 956 fits and 588 admissions, only four above the minimum. Every locked parent remained in prevalence and recall. Two-band coverage after filtering was 954/956, versus 1,388/1,670 in the opened reference. Of admitted parents 587 had both bands for the released Superphot+ fold. This released redshift-free model used its original normalization and posterior averaging. External training disjointness is unverified.\n')
    line('CasJobs job 120046249 returned 36,065 rows. The angular check removed 34 outside the exact radius. PS1-STRM was released 2020-10-08. No imaging overlap was detected. The permitted CasJobs list lacked DR14. The original eligible DR14 galaxy records covered only five search centers, with two dated matches. The [host record](G7_HOSTS.md) explains the photo-z fallback. Unknown catalogue training overlap, association errors and release-specific coverage differences remain.\n')
    table(['Host inventory','Count / 956 and % [95% CI]'],[[k,inv(v,956)] for block in [h['status'],h['methods']] for k,v in block.items()])
    line('The earlier R1 aggregates included 833 and 10 G7-linked parents. The [exposure ledger](G7_PROTOCOL_DRAFT.md) gives all sixteen disclosures. The supplied registry imbalance was 28/37 Ibc versus 0/919 controls. G7 shares seasons with development, which included observations through June 2026. G7 required two bands and underrepresents the single-band weakness. The comparison concerns selected, previously withheld identities. It cannot establish a general false-positive guarantee, transfer to later seasons, host causality, perfect IIb rejection or state-of-the-art performance.\n')
    line('## Reproducibility\n')
    line('The synthetic pandas fix preceded real gate inference. The catalogue byte-digest binding was corrected before host features were produced. No stage failure or quality rerun occurred. All model outputs were frozen before the label join. Files and arithmetic were checked without a new prediction or evaluation.\n')
    table(['Record','Commit or SHA-256'],[['Registration',GO],['Compatibility','b6aa006f962be62c54d6201a266458d7f5a8473f'],['Queue lock',check['queue_commit']],['Queue ledger',check['ledger']],['Queue receipt',check['receipt']],['C2 config',sha('freeze/config.json')],['C2 model',sha('freeze/candidate.joblib')],['Outcome execution base',r['commit']],['Outcome receipt',sha(B/'receipt.json')]])
    line('[Protocol](G7_PROTOCOL.md) · [Amendments and paper wording](G7_GO.md) · [Verification](release/queue_verification.json) · [Results](release/outcomes/summary.csv) · [Intervals](release/outcomes/paired.csv) · [Execution record](release/outcomes/receipt.json)')
    with Path('G7_RESULTS.md').open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(out)+'\n')
    print('Verified summary arithmetic, strata, contrasts, memberships and committed hashes.')
if __name__=='__main__':main()
