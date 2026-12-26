"""Pack the revised study beside its frozen inputs, without replacing the original archive."""
from compile_cases import HERE,ROOT,OUT
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from hashlib import sha256

def digest(data):
    return sha256(data).hexdigest()

def main():
    hashes={s.split('  ')[1]:s.split('  ')[0] for s in (OUT/'SHA256SUMS.txt').read_text().splitlines()}
    original=OUT/'OANet09_review.zip'
    assert digest(original.read_bytes())==hashes[original.name]
    with ZipFile(original) as z:
        files={k:z.read(k) for k in z.namelist() if k!='SHA256SUMS.txt'}
    new=list(HERE.glob('*'))+[OUT/'pdf'/'confirmed_cases.pdf',OUT/'pdf'/'oanet09_cases.pdf',
        OUT/'confirmed_cases.html',OUT/'case_checks.json']+list(OUT.glob('case_*.csv'))
    new.extend(OUT/x for x in ['all_cases.csv','multi_group_cases.csv','confirmed_cases.csv'])
    for path in new:
        if not path.is_file() or path.suffix not in ('.csv','.py','.cjs','.md','.tex','.pdf','.json','.html'):
            continue
        key=path.relative_to(ROOT).as_posix()
        assert key not in files
        files[key]=path.read_bytes()
    files['START_HERE.md']=b"""# OANet 0.9 case evidence revision

Extract this archive before opening local links. This is a private research copy.

1. [Five selected objects and all 37 corroborated Ibc cases](output/pdf/confirmed_cases.pdf)
2. [Revised paper with Table 3 and Sections 5.1 and 5.2](output/pdf/oanet09_cases.pdf)
3. [Search all cases and open their sources](output/confirmed_cases.html)
4. [Evidence definitions, limitations and rebuild instructions](confirmation/README.md)
5. [Editable manuscript](confirmation/oanet09_cases.tex)

The root README, prior audit, original paper and tables preserve the earlier snapshot. Use the linked revision above for the expanded results. The case-level evidence does not certify new blinded reviews. Source rights, author details, independent review and external validation remain open. Do not use this package as a public data deposit.
"""
    files['SHA256SUMS.txt']=''.join(f'{digest(files[k])}  {k}\n' for k in sorted(files)).encode()
    out=OUT/'OANet09_cases_review.zip'
    with ZipFile(out,'w') as z:
        for name,data in sorted(files.items()):
            assert not name.startswith('/') and '..' not in name
            z.writestr(ZipInfo(name,(2026,12,21,0,0,0)),data,compress_type=ZIP_DEFLATED,compresslevel=7)
    with ZipFile(out) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(files)
        for line in z.read('SHA256SUMS.txt').decode().splitlines():
            h,k=line.split('  ')
            assert digest(z.read(k))==h
    print(out,len(files),out.stat().st_size,'bytes, every archive member verified')
    (OUT/'case_archive.sha256').write_bytes(f'{digest(out.read_bytes())}  {out.name}\n'.encode())

if __name__=='__main__':
    main()
