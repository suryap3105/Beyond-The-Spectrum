"""Inventory of historical *aggregate* tables, not model refits. Run offline."""
from pathlib import Path
import pandas as pd
import numpy as np
from hashlib import sha256

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent

def sources():
    keys={'metrics','timing_metrics','ablation','ablations','joint_metrics','development_metrics',
          'dev_metrics','repair_metrics','nested_metrics','full_grid','history','performance',
          'ranking_metrics','comparison','recovery_comparison','short_recovery_comparison',
          'short_discrimination','discrimination','models','transfer','operating_points','temporal_metrics',
          'archive_metrics','field_metrics','seasons_metrics','time_metrics','outside_metrics',
          'bridge_metrics','additive_metrics','paper_metrics','thresholds',
          'stage_metrics','fusion','sparse','pilot_metrics','development_sequential',
          'oracle_metrics','sensitivity_metrics','budget_metrics','chronological','later','gates'}
    for d in sorted(ROOT.glob('v1*')):
        if not d.is_dir() or 'qualification' in d.name:
            continue
        for sub in [d,d/'results',d/'results'/'development']:
            for p in sorted(sub.glob('*.csv')):
                if p.stem in keys and p.stat().st_size<10_000_000:
                    yield p
    for p in ['oanet_0.9/results/metrics.csv','oanet_0.9/models/research_v2/metrics.csv',
              'oanet_0.8/results/phase6_ladder.csv','oanet_0.8/results/recall_calls.csv',
              'oanet_0.8/results/ablation.csv','oanet_0.8/results/dropout_metrics.csv',
              'oanet_0.8/results/two_stage_metrics.csv','oanet_0.8/results/fixed_phase_metrics.csv']:
        if (ROOT/p).is_file():
            yield ROOT/p

def collect():
    table=[]
    ledger=[]
    for p in sources():
        df=pd.read_csv(p,low_memory=False)
        rel=p.relative_to(ROOT).as_posix()
        fields={k.lower():k for k in df}
        if set(fields)&{'parent','object_id','oid','ra','ztf_id'}:
            continue
        if not set(fields)&{'ap','tp','ap_all','hits','macro_f1','ranktp32','paired_ap','precision_083','tp32','rank_tp'}:
            continue
        # Retain the source row for every aggregate. Group and variant have local meanings.
        q=pd.DataFrame({'source':rel,'row':np.arange(2,len(df)+2)})
        for dest,names in dict(model='key policy_id model method arm attempt policy candidate',
                         cohort='population subset group panel cohort sample',n='enrolled n eligible',
                         supported='supported scored',positive='ibc positive positives p',ap='ap',
                         tp='tp hits',fp='fp false_calls',recall='recall',precision='precision',
                         macro='macro_f1',brier='brier',loss='loss logloss',r02='low',
                         fpr='fpr',tp32='tp32',fp32='fp32',tp56='tp56',fp56='fp56').items():
            for key in names.split():
                if key in fields:
                    q[dest]=df[fields[key]]
                    break
        if 'model' not in q:
            q['model']=p.stem
        for key in ('cohort','group','population','subset','panel','survey','sample','arm','rule','policy','design','origin',
                    'view','cut_rule','budget','day','arch','mode','base','branch','variant','aggregation','cal','fold'):
            if key in fields:
                q['source_'+key]=df[fields[key]]
        if 'ap' in q:
            ap=pd.to_numeric(q.ap,errors='coerce')
            assert ap.dropna().between(0,1).all(),rel
        if {'tp','positive'}.issubset(q):
            assert not (pd.to_numeric(q.tp,errors='coerce')>pd.to_numeric(q.positive,errors='coerce')).any(),rel
        table.append(q)
        ledger.append(dict(source=rel,sha256=sha256(p.read_bytes()).hexdigest(),rows=len(q),
                           model_keys=q.model.nunique(),columns=' '.join(df.columns)))
    rows=pd.concat(table,ignore_index=True)
    rows.to_csv(OUT/'historical_rows.csv.gz',index=False)
    df=pd.DataFrame(ledger)
    df.to_csv(OUT/'historical_sources.csv',index=False)
    print('aggregate files, rows, directories',len(df),len(rows),df.source.str.split('/').str[0].nunique())
    print(df.source.str.split('/').str[0].unique())
    # Text history, including studies without classifiers and negative decisions
    refs=[ROOT/'EXPERIMENTATION_HISTORY.md']
    for k in ['v1*','observation_aware*','oanet*','paper_diagnostics']:
        for d in sorted(ROOT.glob(k)):
            refs.extend(sorted(d.glob('*.md')))
    refs.extend([ROOT/'oanet_0.9/audit/FINAL_SCIENTIFIC_AUDIT.md',
                 ROOT/'observation_aware_v07_3/results/comparison/comparison.md'])
    pd.DataFrame([dict(source=p.relative_to(ROOT).as_posix(),sha256=sha256(p.read_bytes()).hexdigest(),
                       title=p.read_text(encoding='utf-8-sig').splitlines()[0]) for p in refs]).to_csv(
        OUT/'study_index.csv',index=False)

if __name__=='__main__':
    collect()
