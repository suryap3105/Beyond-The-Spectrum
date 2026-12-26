"""Build a private, compact review kit and validate every archived file."""
from pathlib import Path
import hashlib, json, re, zipfile
from html.parser import HTMLParser
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'

def sha(data):
    return hashlib.sha256(data).hexdigest()

class Inspector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cases=0
        self.links=0
    def handle_starttag(self,tag,attrs):
        if tag=='details':
            self.cases+=1
        if tag=='a':
            self.links+=1
            assert urlparse(dict(attrs)['href']).scheme=='https'

def validate():
    for name,total in [('replay',35),('detection_replay',27)]:
        receipt=json.loads((OUT/f'{name}.json').read_text(encoding='utf8'))
        assert len(receipt['byte_matches'])==total
        for file,h in receipt['byte_matches'].items():
            assert sha((ROOT/file).read_bytes())==h,file
    assert json.loads((OUT/'checks.json').read_text())['arithmetic_checks']==311
    assert sha((ROOT/'data/detections.parquet').read_bytes())=='99d9396e470a545a01bd237bb898051288eab52276e2372571265df36a1c5759'
    doc=Inspector()
    doc.feed((OUT/'labels.html').read_text(encoding='utf-8'))
    assert doc.cases==137 and doc.links>=137
    article=(ROOT/'paper/oanet09.tex').read_text(encoding='utf-8')
    cited=set(re.findall(r'\\cite[tp]\{([^}]+)\}',article))
    used={key for s in cited for key in s.split(',')}
    defined=set(re.findall(r'\\bibitem\[[^\]]+\]\{([^}]+)\}',article))
    assert used==defined and len(used)==12
    word_count=len(article.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0].split())
    assert word_count<=250
    assert (OUT/'pdf/oanet09.pdf').read_bytes().startswith(b'%PDF')
    print(f'{doc.cases} object cards, {doc.links} links, {len(used)} cited works, {word_count} abstract words')

def bundle(name,files):
    file=OUT/(name+'.zip')
    contents={f.relative_to(ROOT).as_posix():f.read_bytes() for f in sorted(set(files))}
    assert all('..' not in p and not p.startswith('/') for p in contents)
    manifest=''.join(f'{sha(data)}  {key}\n' for key,data in contents.items())
    contents['SHA256SUMS.txt']=manifest.encode()
    with zipfile.ZipFile(file,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for key,data in contents.items():
            info=zipfile.ZipInfo(key,(2026,12,20,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,data)
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(contents)
        for key,data in contents.items():
            assert z.read(key)==data
    print(file.name,len(contents),file.stat().st_size)
    return f'{sha(file.read_bytes())}  {file.name}\n'

if __name__=='__main__':
    validate()
    paper=[*ROOT.glob('paper/*.tex'),*ROOT.glob('paper/*.pdf'),ROOT/'paper/README.md']
    documents=[*ROOT.glob('*.md'),OUT/'pdf/oanet09.pdf',OUT/'labels.html',OUT/'checks.json',OUT/'replay.json',OUT/'detection_replay.json']
    code=[*ROOT.glob('*.py'),*ROOT.glob('tests/*.py'),ROOT/'requirements.txt']
    science=[*ROOT.glob('results/*.csv'),*ROOT.glob('data/*.csv'),ROOT/'data/public_metadata.jsonl',ROOT/'data/detections.parquet']
    a=bundle('OANet09_review',documents+paper+code+science)
    b=bundle('OANet09_manuscript',paper+[OUT/'pdf/oanet09.pdf',ROOT/'COVER_LETTER.md'])
    (OUT/'SHA256SUMS.txt').write_text(a+b,encoding='utf-8')
