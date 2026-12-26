import json,re,unicodedata
from pathlib import Path
def esc(t):
 t=t.replace('π',r'$\pi$').replace('&',r'\&').replace('–','--').replace('—','---').replace('“','\x60\x60').replace('”',"''").replace('’',"'")
 return t.replace('ž',r'\v{z}').replace('č',r'\v{c}').replace('Š',r'\v{S}')
def cites():
 s='\n'.join(Path(n+'.tex').read_text(encoding='utf8') for n in ['Ranking','methods','findings','endmatter'])
 return list(dict.fromkeys(k for m in re.findall(r'\\cite(?:\[[^\]]*\])?\{([^}]+)\}',s)for k in m.split(',')))
def auth(pair):
 given,family=pair
 family=family.replace('\xa0','~')
 if family.isupper():family=family.title()
 return '~'.join('-'.join(y[0]+'.' for y in x.split('-') if y)for x in given.split())+'~'+family
def line(k,v):
 a=v['authors'];names=list(map(auth,a))
 au=names[0]+r' \emph{et al.}' if len(a)>6 else (', '.join(names[:-1])+(','if len(a)>2 else '')+' and ' if len(a)>1 else '')+names[-1]
 title=v['title']
 if k=='psnid':title='Cosmology with photometrically classified Type Ia supernovae from the SDSS-II Supernova Survey'
 if title.isupper():title=title.capitalize().replace('2mass','2MASS')
 vn={'The Astrophysical Journal':'Astrophys. J.','The Astrophysical Journal Supplement Series':'Astrophys. J. Suppl. Ser.','The Astronomical Journal':'Astron. J.','Science Advances':'Sci. Adv.','Monthly Notices of the Royal Astronomical Society':'Mon. Not. R. Astron. Soc.','Publications of the Astronomical Society of the Pacific':'Publ. Astron. Soc. Pac.','Advances in Neural Information Processing Systems':'Adv. Neural Inf. Process. Syst.','Astronomy & Astrophysics':'Astron. Astrophys.','Journal of the American Statistical Association':'J. Amer. Stat. Assoc.','Scandinavian Journal of Statistics':'Scand. J. Statist.','International Conference on Learning Representations':'Proc. Int. Conf. Learn. Represent.','Machine Learning':'Mach. Learn.','Statistical Science':'Statist. Sci.'}.get(v['venue'],v['venue'])
 if k=='piro':vn='Astrophys. J. Lett.'
 x=esc(au)+", \x60\x60"+esc(title)+",'' "+('in ' if k in ('shift','alibi','lgb','resspect')else '')+r'\emph{'+esc(vn)+'}'
 if v['vol']:x+=', vol.~'+v['vol']
 p=v['pages']
 if p:x+=(', pp.~' if '-'in p else ', p.~' if k in ('arnett','popov') else ', Art.~no.~')+p.replace('-','--')
 x+=', '+str(v['year'])
 if v['doi']:x+=r', doi: \url{'+v['doi']+'}'
 return r'\bibitem{'+k+'} '+x+'.'
def build():
 db=json.load(open('evidence/references_v3.json'));keys=cites();assert set(keys)==set(db),(set(keys)^set(db))
 tex=['\\begin{thebibliography}{99}']
 report=['# Bibliographic audit','','All entries below were checked against publisher-deposited Crossref metadata, DataCite records for the two data products, or the indicated proceedings and issue records. Full author lists are preserved in evidence/references_v3.json. The typeset list uses the first author and et al. above six authors. Article titles retain proper names. Journal abbreviations and capitalization follow the publication style.','','| No. | Verified work | Venue and year | Record |','|---|---|---|---|']
 for i,k in enumerate(keys,1):
  v=db[k];tex.append(line(k,v));report.append(f"| {i} | {v['authors'][0][1]} ({len(v['authors'])} authors) · {v['title']} | {v['venue']} {v['year']} | [{v['doi'] or 'Source record, no DOI on record'}]({v['url']}) |")
 tex.append('\\end{thebibliography}')
 report.extend(['','## Specific checks','','* [Superphot+](https://arxiv.org/pdf/2403.07975) §5.4 Table 3 gives 34 in the Ib/c column of the 57-event IIb row. The figure for excluded types was checked against the journal extract as well. It is not part of either matched sample.','* [SNCosmo source list](https://sncosmo.readthedocs.io/en/stable/source-list.html) identifies the Taylor et al. T23 SALT2 surface selected by the implementation. The Taylor study compares both families. The code selected SALT2.','* [Oxford issue record](https://academic.oup.com/mnras/article/500/2/1633/5899759) gives January 2021 for Beck et al. The online release and catalog availability were in 2020.','* The DOI-like JSTOR identifier proposed for Holm did not return Crossref metadata. It was omitted. The journal issue verifies Holm, title, volume, year and pages. The two NeurIPS records and the ICLR record are cited as proceedings entries without inferred DOIs. No arXiv identifiers are substituted for journal DOIs.','* Crossref sometimes records only a first page. The citations to Arnett and Popov use the deposited first page. Grant numbers in the acknowledgments were transcribed from provider credit blocks.','* No unverified research citation was retained. The bibliography does not imply independent reproduction of published classifier scores.'])
 report.extend(['','## Revision checks','','* Superphot+ Figure 6, Section 5.1, default five-class gradient boosting without redshift, ten folds on 6,061 spectroscopically classified events. The Ib/c diagonal of the column-normalized purity matrix reads 0.28 (+0.03, −0.03), 200 true Ib/c among 713 predictions. No confidence cut. This is context only. [Paper, Figure 6](https://arxiv.org/pdf/2403.07975#page=13).','* Seven added works were checked by title, authors, venue, DOI and pagination against Crossref records and publication or author pages. Ishida et al. and Möller and de Boissière have earlier online dates. We use the volume years 2019 and 2020. RESSPECT is a conference paper. Original records for this revision are in reference_records/.','* The earlier bibliography was cross-checked against the archived verification records. No literature result enters the queue comparison. The diffusion coefficient 13.7 is attributed to the actual implementation in the release, not to a universally fixed constant.'])
 return '\n'.join(tex)+'\n','\n'.join(report)+'\n'
if __name__=='__main__':
 for name,s in zip(['references.tex','REFERENCE_CHECK.md'],build()):Path(name).write_text(s,encoding='utf8')
