from fetch_h import *
if __name__=='__main__':
    lock()
    p=D/'extension.json';q=D/'extension.sha256'
    if not q.exists():q.write_text(sha(p)+'\n')
    assert sha(p)==q.read_text().strip()
    c='https://cdsarc.cds.unistra.fr/ftp/J/A+A/651/A81/'
    targets={'ptf.src':'https://arxiv.org/src/2010.08392','ptf_readme.txt':c+'ReadMe','ptf.tsv':'https://vizier.cds.unistra.fr/viz-bin/asu-tsv?-source=J/A%2bA/651/A81&-out.all&-out.max=100000',
           'ptf_list.html':c,'ptf_alt.txt':'https://cdsarc.u-strasbg.fr/ftp/J/A+A/651/A81/ReadMe'}
    grab(targets,'ptf_sources.json')
