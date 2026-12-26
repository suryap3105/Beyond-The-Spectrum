"""Consolidated paired counts, including previously missed and newly lost identities."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy.stats import binomtest
HERE=Path(__file__).resolve().parent

def compare(y,before,after):
    def changes(mask):
        old=before&mask
        new=after&mask
        add=list(mask.index[new&~old])
        lost=list(mask.index[old&~new])
        discord=len(lost)+len(add)
        return dict(before=int(old.sum()),after=int(new.sum()),retained=int((old&new).sum()),
                    added=add,lost=lost,paired_p=binomtest(len(add),discord).pvalue if discord else 1.)
    return dict(positive=changes(y),negative=changes(~y))

def run():
    d=pd.read_csv(HERE/'events.csv',index_col='parent',low_memory=False)
    a=d[d.arm.eq('assisted')].copy()
    b=d[d.arm.eq('blind')].copy()
    assert a.index.is_unique and b.index.is_unique
    assert a.loc[b.index].oid.equals(b.oid) and a.loc[b.index].label.equals(b.label)
    out={}
    paired=[]
    for period,v in [*list(a.groupby('period')),('archive_transfer',a[a.period.isin(['2025','2026'])])]:
        y=v.family.eq('Ibc')
        r={}
        for base,new in [('panel','previous'),('panel','automatic'),('previous','automatic'),
                         ('automatic','protected'),('protected','test_caps'),('protected','test_veto'),
                         ('automatic','test_current'),('protected','wide')]:
            r[base+'_to_'+new]=compare(y,v[base],v[new].astype(bool))
        if period=='2021-23':
            for pol in ['automatic','protected','test_veto','test_caps','test_current']:
                r['original_to_'+pol]=compare(y,v.historical.astype(bool),v[pol].astype(bool))
        else:
            for pol in ['automatic','protected']:
                r['redshift_'+pol]=compare(y,b.loc[v.index,pol],v[pol])
                any_route=v[pol]|b.loc[v.index,pol]
                paired.append(dict(period=period,decision=pol,assisted_tp=int((v[pol]&y).sum()),
                                   assisted_fp=int((v[pol]&~y).sum()),blind_tp=int((b.loc[v.index,pol]&y).sum()),
                                   blind_fp=int((b.loc[v.index,pol]&~y).sum()),either_tp=int((any_route&y).sum()),
                                   either_fp=int((any_route&~y).sum())))
        for gate in ['protected','test_veto','test_caps']:
            mask=v[gate].astype(bool)
            missing=(v.protected&y&~mask).sum()
            print(period,gate,int((mask&y).sum()),int((mask&~y).sum()),'loss vs protected',int(missing))
        out[period]=r
    (HERE/'identity_changes.json').write_text(json.dumps(out,indent=2))
    pd.DataFrame(paired).to_csv(HERE/'redshift_pairs.csv',index=False)
    joint=pd.read_csv(HERE/'shared_scores.csv')
    assert not set(joint.name.str.lower())&set(pd.read_csv(HERE/'shared_references.csv').ref)
    assert not joint.duplicated(['name','epoch','region']).any()
    assert set(joint[joint.panel.eq('first_panel')].name).isdisjoint(joint[joint.panel.eq('challenge')].name)
    print('Shared library has no target name matches')
if __name__=='__main__':run()

