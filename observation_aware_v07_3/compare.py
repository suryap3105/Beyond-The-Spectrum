"""Read historical aggregate output only. No model loads or rescores."""
from core import *
import itertools
B=W/'v10_n7_baseline'
def snapshots():
    # Pin only selected aggregate tables and study narratives. No per-object score files.
    groups=sorted(x for x in W.glob('v10*') if x.is_dir())+[W/'paper_diagnostics']+[W/('observation_aware_v0'+str(i)) for i in range(1,8)]+[R,T]
    paths={W/'EXPERIMENTATION_HISTORY.md',Q/'results/floors.csv',W/'v10_n8_qualification_101/PROTOCOL.md',CSP}
    for d in groups:
        for nm in ('README.md','protocol.md','REVIEW.md','v10_n7_baseline_lock.md','RESEARCH.md','AUDIT.md'):
            if (d/nm).is_file():paths.add(d/nm)
        for base in (d,d/'results',d/'first_pass/results',d/'results/factorial',d/'results/development'):
            for p in base.glob('*.csv'):
                if p.stat().st_size>12000000 or re.search('parent|event|score[s]?_by|prediction|blind|private|case_|individual|identit|training|catalog|_labels|^scores|v11',p.name,re.I):continue
                with p.open(encoding='utf-8-sig',errors='replace') as f:cols=set(f.readline().strip().lower().split(','))
                if cols & {'parent_id','parent','object_id','ztfid','object','event','candidate_id','ra','dec','snid','event_id','truth','source_id'}:continue
                if cols & {'ap','auc','auroc','recall','fpr','f1','tp','fp','ibc_ap','macro_f1','accuracy','logloss','pauc','macro_f1_argmax','rank_tp','average_precision','partial_auc','recall_ibc'}:
                    paths.add(p)
    return {p.relative_to(W).as_posix():sha(p) for p in sorted(paths)}
def fmt(s):
    return '—' if number(s)==None else str(round(float(s),4))
def comparison(out):
    p=out/'comparison'
    studies=[];records=[];index=[]
    for rel,h in sorted(load(D/'archived.json').items()):
        file=W/rel;need(sha(file)==h,'input drift '+rel)
        if file.name=='README.md' or file.name in ('v10_n7_baseline_lock.md','protocol.md','EXPERIMENTATION_HISTORY.md'):
            excerpt=file.read_text(encoding='utf-8-sig').strip().splitlines()
            studies.append(dict(study=rel.split('/')[0],title=excerpt[0].strip('# '),source=rel,
                archive_summary=' '.join(x.strip() for x in excerpt[1:9] if x and not x.startswith(('#','|','[')))[:800],sha=h))
        if file.suffix!='.csv' or file.name=='floors.csv':continue
        tab=rows(file);methods=set()
        for i,row in enumerate(tab,2):
            small={k.lower():v for k,v in row.items() if k}
            def get(keys):return next((small[k] for k in keys.split() if small.get(k)),'')
            model=get('model method arm key view variant classifier estimator candidate representation system approach strategy head features name configuration policy channel trial') or '(table context)'
            methods.add(model)
            records.append(dict(study=rel.split('/')[0],source=rel,line=i,model=model,
                panel=get('panel population subset group source dataset split cohort sample domain evaluation'),rule=get('rule budget operating_point'),
                n=get('n enrolled total'),Ibc=get('ibc positive positives'),TP=get('tp'),FP=get('fp'),recall=get('recall recall_ibc'),
                FPR=get('fpr'),AP=get('ap ibc_ap average_precision'),AUC=get('auc auroc'),macro_F1=get('macro_f1'),loss=get('loss logloss'),
                native_fields=row))
        index.append(dict(source=rel,sha256=h,rows=len(tab),methods=sorted(methods)))
    table(p/'studies.csv',studies);table(p/'tables.csv',index);table(p/'all_metrics.csv',records)
    history=(W/'EXPERIMENTATION_HISTORY.md').read_text(encoding='utf-8-sig')
    table(p/'early_studies.csv',[dict(stage=a.strip(),result=b.strip())for l in history.split('## V9.9.1')[0].splitlines() if l.startswith('| ') and l.count('|')==3 for a,b in [l.strip('|').split('|')] if a.strip() not in ('Version','Stage')])
    v99=history.split('### Comparison on the already opened later sample')[1].split('The full enrollment')[0]
    arms=rows(W/'v10_n8/results/operating_points.csv')
    table(p/'arms.csv',arms)
    paired=[]
    for batch in sorted(set((x['panel'],x['aggregation'],x['budget'])for x in arms)):
        group=[x for x in arms if (x['panel'],x['aggregation'],x['budget'])==batch]
        need(len(set((x['positive'],x['negative']) for x in group))==1,'denominators')
        for x,y in itertools.combinations(group,2):
            delta={k:float(y[k])-float(x[k]) if number(x[k])!=None and number(y[k])!=None else '' for k in ['TP','FP','recall','FPR','AP','pAUC','PPV083']}
            paired.append(dict(panel=batch[0],aggregation=batch[1],budget=batch[2],base=x['model'],alternative=y['model'],**delta))
    table(p/'pairwise.csv',paired)
    lit=rows(D/'literature.csv')
    table(p/'published.csv',[dict(**x,source='https://arxiv.org/abs/'+x['arxiv'],reproduced=False)for x in lit])
    report=['# Which models can be compared directly?','Surya · OANet 0.7.3',
        'H and B remain frozen. The historical chronological panel shows no additional Ibc recovery for B at the binding cut. Opening the enriched panel changes the conclusion. Neither panel qualifies a model. OANet 0.7.3 estimates phases and has no classifier score.',
        '## Frozen arms on shared historical panels',
        'A denotes H. B is the development comparator. C and D are diagnostic. Each row uses the primary aggregation and its own binding threshold. PPV uses 8.3% standardization. Blank precision means there were no calls. The panels overlap. Never pool them.',
        '|Panel|Arm|N|Ibc|TP|FP|Recall|FPR|PPV|AP|Partial AUC|Gains vs H|Losses vs H|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in arms:
        if a['budget']=='binding' and a['aggregation']=='primary':
            report.append('|'+a['panel']+'|'+a['model']+'|'+'|'.join(fmt(a[k])for k in 'n positive TP FP recall FPR PPV083 AP pAUC gain lost'.split())+'|')
    report+=['','[Original operating points](arms.csv) include uncertainty intervals, secondary budgets and paired statistics. [All within-panel arm contrasts](pairwise.csv) subtract the base from the alternative. These contrasts are descriptive.','## Earlier detection-qualified comparison',v99.strip(),
        '## Earlier experiments and ablations',
        f'The [metric index](tables.csv) points to {len(records):,} rows in {len(index)} archived aggregate tables. [All metrics](all_metrics.csv) preserves every original field as JSON alongside selected columns. Filter by source, panel, rule, population, horizon and aggregation before comparing. An empty cell means unavailable. [Study summaries](studies.csv) cover later versions. The scan covers top-level and results tables and specified nested analysis folders with recognized metric headers. Per-object predictions, private files, qualification outcomes and unrecoverable runs are outside this index.',
        '|Stage|Historical result|','|---|---|']
    report+=['|'+x['stage']+'|'+x['result']+'|' for x in rows(p/'early_studies.csv')]
    report+=['','## Literature through December 2026','Targeted searches of arXiv and publisher pages include preprints. Links lead to the research records. Accuracy, average precision, macro F1 and recall under a false-positive limit answer different questions. These external studies have no shared qualification denominator. No cross-study rank or superiority claim follows.',
        '|Study|Population|Approach|Reported result|Limit on comparison|','|---|---|---|---|---|']
    report.extend('|['+x['model']+'](https://arxiv.org/abs/'+x['arxiv']+')|'+'|'.join(list(x.values())[2:])+'|'for x in lit)
    report+=['','## Requirements for a future comparison','Use independently approved, disjoint parents. Freeze class mapping including IIb, reference redshift availability, observation horizon, filters, forced-flux access, missingness and thresholds before any scoring. Keep abstentions in the denominator. Compare false alerts, ordinary subtype recovery and paired gains and losses on exactly the same parents. Report uncertainty by reviewed dependence block. A new comparator requires its own approval and multiplicity plan.']
    write(p/'comparison.md','\n'.join(x+'\n' if not x.startswith('|') else x for x in report))
