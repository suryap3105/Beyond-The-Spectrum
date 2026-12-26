"""Create the LaTeX tables directly from checked results, then compile offline."""
import os
from pathlib import Path
import pandas as pd
import subprocess

ROOT=Path(__file__).resolve().parent
PAPER=ROOT/'paper'
OUT=ROOT/'output/pdf'
def write_tables():
    met=pd.read_csv(ROOT/'results/metrics.csv').set_index(['panel','group','arm'])
    def emit(name,lines):
        (PAPER/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')
    rows=[]
    for panel in ('ATLAS','ZTF'):
        for y in ('2021','2022','2023','all'):
            a,b=(met.loc[panel,y,arm] for arm in ('Villar','OANet'))
            tag=panel if y=='2021' else ''
            rows.append(f'{tag} & {y.capitalize()} & {a.N:.0f} & {a.P:.0f} & {a.Brier:.5f} & {b.Brier:.5f} & {a.hits:.0f} & {b.hits:.0f} '+r'\\')
        if panel=='ATLAS':
            rows.append(r'\midrule')
    emit('seasons',rows)
    rows=[]
    for a,t in [('Prior','Early fraction'),('Villar','Fitted curves'),('Boost','Fitted + boosting'),
                ('Observe','Observation'),('Shape','Shape'),('Joint','Joint'),('Bright','Joint + scale'),
                ('AugShape','Aug. shape'),('AugJoint','Aug. joint'),('OANet','OANet')]:
        vals=[met.loc[p,'all',a] for p in ('ATLAS','ZTF')]
        rows.append(t+' & '+' & '.join(f'{r.Brier:.5f} & {r.AP:.3f}' for r in vals)+r' \\')
    emit('ablations',rows)

def main():
    write_tables()
    OUT.mkdir(exist_ok=True,parents=True)
    os.environ['SOURCE_DATE_EPOCH']='1797724800'
    subprocess.run(['tectonic','--only-cached','--untrusted','--keep-logs','--outdir',str(OUT),'oanet09.tex'],cwd=PAPER,check=True)
    log=(OUT/'oanet09.log').read_text(encoding='utf8',errors='replace')
    for l in log.splitlines():
        if 'Overfull' in l or 'undefined' in l or 'Citation' in l:
            print(l)
if __name__=='__main__':
    main()
