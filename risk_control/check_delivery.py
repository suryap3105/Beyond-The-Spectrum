"""Read-only independent recount of the delivered benchmarks, draws and files."""
from pathlib import Path
import hashlib, csv, io, re, zipfile, json, math
from collections import Counter
base=Path(__file__).resolve().parent.parent
def rows(name):
    with (base/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def digest(name):return hashlib.sha256((base/name).read_bytes()).hexdigest()
def run():
    docs=['audit/GENERALIZATION_DECISION.md','sparse/TIME_MOD_ATTNN_REPORT.md',
          'verification/TWO_PHASE_DESIGN.md','risk_control/NP_METHOD.md',
          'validation/CHRONOLOGICAL_RESULTS.md','validation/DISTRIBUTION_SHIFT.md']
    for name in docs:
        path=base/name
        text=path.read_text(encoding='utf-8')
        assert len(text)>2000 and '§' not in text and digest('risk_control/run/protocol.json') in text
        assert digest('risk_control/run/thresholds.json') in text
        for ref in re.findall(r'\]\(([^)]+)\)',text):
            if not ref.startswith('https:'):assert (path.parent/ref).is_file(),ref
    sample=rows('verification/spectral_sampling.csv')
    known=rows('verification/catalogue_only.csv')
    cal=rows('risk_control/calibration_results.csv')
    adm=rows('sparse/admission_recovery.csv')
    assert (len(sample),len(known),len(cal),len(adm))==(6277,6277,60,180)
    assert len({a['parent'].lower() for a in sample})==6277
    assert len({a['token'] for a in sample})==6277
    sizes=Counter(a['stratum'] for a in sample)
    selected=Counter(a['stratum'] for a in sample if a['draw']=='True')
    assert sum(selected.values())==818
    for a in sample:
        key=a['stratum']
        assert int(a['stratum_n'])==sizes[key] and int(a['draw_n'])==selected[key]
        assert math.isclose(float(a['pi']),selected[key]/sizes[key])
        assert math.isclose(float(a['ipw']),sizes[key]/selected[key])
    seal=json.loads((base/'verification/draw.json').read_text())
    assert seal['sampling']==digest('verification/spectral_sampling.csv')
    assert seal['template']==digest('verification/review_template.csv')
    assert seal['thresholds']==digest('risk_control/run/thresholds.json')
    assert all(not value for a in rows('verification/review_template.csv') for k,value in a.items() if k!='token')
    for a in cal:
        if a['survey']=='ZTF':
            assert float(a['rank'])==474 and float(a['bound'])<=.05<float(a['previous_rank_bound'])
            assert math.isclose(.9925**474,float(a['bound']))
        else:assert not a['threshold'] and not a['rank'] and a['n']=='91'
    import pandas as pd
    pred=pd.read_parquet(base/'risk_control/run/locked.parquet')
    s=pd.DataFrame(sample).set_index('parent')
    truth=pd.DataFrame(known).set_index('parent').label.isin(['SN Ib','SN Ib/c','SN Ic','SN Ic-BL'])
    t=pred.join(s[['role','year','survey']]).join(truth.rename('positive'))
    for row in cal:
        arm=row['arm']
        data=t.xs(int(row['horizon']),level='horizon')
        g=data[(data.survey==row['survey'])&data.role.eq('calibration')]
        sel=g[arm+'_call'].eq('automatic')
        if row['survey']=='ZTF':
            assert math.isclose(g.loc[~g.positive,arm].max(),float(row['threshold']))
            assert sel.sum()==float(row['held_out_tp']) and len(g)==499
        else:assert not sel.any() and len(g)==114
    hist=pd.read_csv(base/'ibc_comparison/direct/events.csv',usecols=['parent','arm','label','initial','automatic','protected'])
    hist=hist[hist.arm=='assisted'].set_index('parent')
    assert hist.index.is_unique and len(hist)==5664
    outer=t[t.role.eq('outer')].join(hist)
    assert outer.positive.eq(outer.label.isin(['SN Ib','SN Ib/c','SN Ic','SN Ic-BL'])).all()
    outer['period']=outer.year.where(outer.year.astype(int)>=2024,'2021-23')
    checked=0
    for file in ['validation/chronological.csv','sparse/admission_recovery.csv']:
        for row in rows(file):
            arm=row['arm']
            data=outer.xs(int(row['horizon']),level='horizon')
            key=row['period']
            g=data if key=='all_outer' else data[data.year.ge('2025')] if key=='2025-H1_26' else data[data.period==key]
            assert len(g)==int(row['parents']) and g.positive.sum()==int(row['ibc'])
            if arm in ['initial','automatic','protected']:sel=g[arm].astype(bool)
            else:sel=g[arm+'_call'].eq('automatic')
            if 'admitted' in row:
                passed=g[arm+'_admit']
                assert int(row['admitted_ibc'])==(passed&g.positive).sum()
                assert int(row['admitted_controls'])==(passed&~g.positive).sum()
                assert int(row['sparse_admitted'])==(passed&g.positive&g.n.lt(14)).sum()
                assert (sel&~passed).sum()==0
            else:
                assert int(row['tp'])==(sel&g.positive).sum() and int(row['fp'])==(sel&~g.positive).sum()
                assert int(row['retained'])==(sel&g.positive&g.protected).sum()
            checked+=1
    assert checked==378
    with zipfile.ZipFile(base/'verification/blinded_review.zip') as z:
        review=list(csv.DictReader(io.StringIO(z.read('observations.csv').decode())))
        assert len(review)==18 and len(set(a['token'] for a in review))==17
        assert len(z.namelist())==21
        assert {s.at[k,'zone'] for k in s.index[s.token.isin([a['token'] for a in review])]}=={'admitted','near','top','below'}
        for a in review:
            assert -40<=float(a['epoch_days'])<=90 and re.fullmatch(r'R\d{6}_\d+\.csv',a['file'])
            assert hashlib.sha256(z.read(a['file'])).hexdigest()==a['sha256']
    print('OK: 9 outputs and local links, 60 calibrations, 198 benchmark and 180 admission rows, 6,277 probabilities, 818 draws, 18 spectra, blinded forms')
if __name__=='__main__':run()
