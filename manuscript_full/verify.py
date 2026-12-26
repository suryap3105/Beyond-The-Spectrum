"""Check source integrity and transcription of selected aggregate results. No evaluation."""
import csv
import re
from pathlib import Path
from evidence import HERE, INDEX, ROOT, digest, render

def expect(ok, message):
    if not ok:
        raise ValueError(message)

def read(rel):
    return (ROOT / rel).read_text(encoding='utf-8-sig')

def rows(rel):
    return list(csv.DictReader(read(rel).splitlines()))

def compact(s):
    return re.sub(r'\s+', '', s)

def main():
    expect(render() == INDEX.read_text(encoding='utf8'), 'Source fingerprint mismatch')
    main_tex = (HERE / 'OANet.tex').read_text(encoding='utf8')
    doc = re.sub(r'\\input\{(\w+)\}', lambda m:
                 (HERE / (m[1]+'.tex')).read_text(encoding='utf8'), main_tex)
    cites = [key for group in re.findall(r'\\cite\{([^}]+)\}',doc) for key in group.split(',')]
    refs = re.findall(r'\\bibitem\{([^}]+)\}',doc)
    expect(list(dict.fromkeys(cites)) == refs, 'Citation sequence')
    labels = re.findall(r'\\label\{([^}]+)\}',doc)
    expect(len(set(labels)) == len(labels), 'Duplicated label')
    expect(set(re.findall(r'\\ref\{([^}]+)\}',doc)) <= set(labels), 'Figure or table link')
    figures = re.findall(r'\\includegraphics\[[^]]*\]\{([^}]+)\}',doc)
    expect(len(figures)==4 and all((HERE / f).is_file() for f in figures), 'Figures')
    expect(digest(HERE/'figures/shared_misses.pdf') ==
           digest(ROOT/'posthoc_audit/paper/shared_misses.pdf'), 'Misses figure changed')
    print('Source hashes, cross-references,',len(refs),'references and',len(figures),'figures checked')

    norm = compact(doc)
    for row in rows('ibc_comparison/direct/metrics.csv'):
        if row['period']=='2021-23' and row['arm']=='assisted' and row['decision'] in {
            'historical','queue_final','previous','automatic','protected'
        }:
            expect('&'+row['tp']+'&'+row['fp']+'&' in norm, row['decision'])
    for r in rows('oanet_0.9/results/stress.csv'):
        if r['stress']=='thin' and r['panel'] in {'ATLAS','ZTF'} and r['arm'] in {'Villar','OANet'}:
            expect(f"{float(r['mean_change']):.4f}"[1:] in norm, 'Photometry stress test')

    early = rows('host_dev/confirmation/results/queues.csv')
    late = rows('host_dev/host_exploration/results/metrics.csv')
    summary = {r['arm']:r for r in early if r['scope']=='pooled' and r['k']=='25'}
    summary.update({r['arm']:r for r in late if r['scope']=='pooled' and r['k']=='25'
                    and r['arm'] in {'H1','H2'}})
    table = doc.split(r'\label{tab:confirmation}')[1].split(r'\end{tabular*}')[0]
    records = [compact(line).split('&') for line in table.splitlines() if line.count('&')==6][1:]
    expect(len(records)==12 and len(summary)==9, 'Table XI row count')
    def triple(r, key, factor, places):
        x,lo,hi = [float(r[key+s])*factor for s in ('','_lo','_hi')]
        return f'{x:.{places}f}[{lo:.{places}f},{hi:.{places}f}]'
    for num, arm in enumerate(['P0','nested','published','SP','SPcuts','combined','H3','H1','H2']):
        r=summary[arm]
        expect(records[num][2:] == [r['tp']+'/'+r['reviews'],r['fp'],
               triple(r,'precision',100,1),triple(r,'recall',100,1),
               triple(r,'enrichment',1,2)+r'\\'], 'Confirmation transcription '+arm)
    archived = read('posthoc_audit/paper/OANet.tex')
    for i, name in enumerate(['20/29','21/29','14/29']):
        line=next(l for l in archived.splitlines() if '& '+name+' &' in l)
        line=re.sub(r'\\ci\{([^}]+)\}\{([^}]+)\}',r'[\1,\2]',line)
        expect(compact(line).split('&')[2:]==records[i+9][2:], 'Withheld summary '+name)
    figure_text = compact((HERE/'figures.py').read_text(encoding='utf8'))
    for arm in ['P0','SP','nested','published']:
        data=sorted((int(r['k']),int(r['tp'])) for r in early if r['scope']=='pooled' and r['arm']==arm)
        expect(len(data)==3 and compact(str([t for _,t in data])) in figure_text,'Capacity series '+arm)
    print('Selected historical counts, Figure 2 and all 12 numerical rows of Table XI checked')
    if (HERE/'OANet.log').is_file():
        log=(HERE/'OANet.log').read_text(encoding='utf8')
        expect('15 pages' in log and not re.search(
            r'Overfull|Missing character|(?:Citation|Reference) .*undefined|Rerun to get',log),
            'Check typesetting log')
        print('Local typesetting log checked')

if __name__ == '__main__':
    main()
