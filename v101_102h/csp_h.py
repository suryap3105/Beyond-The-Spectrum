from fetch_h import *
if __name__=='__main__':
    targets={'paper18.src':'https://arxiv.org/src/1707.07616','paper23.src':'https://arxiv.org/src/2302.11303',
             'csp18v.tsv':'https://vizier.cds.unistra.fr/viz-bin/asu-tsv?-source=J/A%2bA/609/A134/table1&-out.all&-out.max=200',
             'csp23v.tsv':'https://vizier.cds.unistra.fr/viz-bin/asu-tsv?-source=J/A%2bA/677/A11/table1&-out.all&-out.max=200'}
    grab(targets,'published.json')
