"""Format the sealed H0 rate tables without recomputing or selecting any results."""
from base import *
def tag(row,key):
    if not row.n:return '—'
    return f"{getattr(row,key)} · {100*getattr(row,key+'_rate'):.1f}% [{100*getattr(row,key+'_lo'):.1f}, {100*getattr(row,key+'_hi'):.1f}]"
def main():
    check('tables.py')
    verify(D/'verification')
    verify(D/'audit')
    data=pd.read_csv(D/'audit/coverage.csv')
    text=['# Host coverage and time checks', '',
        'Each result shows count · percent [95% Wilson interval in percent]. The denominator is the number of unique physical parents in the row. Photo-z and spec-z can coexist. A dash means no eligible parent. “Comparison” is the previously examined 2021–23 population. All numbers are retrospective.', '']
    for name,headers,fields in [
        ('Associations',['Associated','Ambiguous','Apparent hostless','Unknown coverage'],['associated','ambiguous','apparent_hostless','unknown_coverage']),
        ('Distance evidence',['Reported photo-z','Usable photo-z','Usable spec-z','Usable distance'],['photo_reported','photo_usable','spec_usable','dist_available']),
        ('Release and imaging checks',['DR14 already released','2MRS table already released','Imaging overlap'],['SDSS_DR14_prior','TwoMRS_prior','contamination']),
        ('Environment availability',['Field supported','Color','Luminosity proxy'],['field_supported','color_available','luminosity_available'])]:
        text+=['## '+name,'','| Period | Class | n | '+' | '.join(headers)+' |','|---|---|---:|'+'---:|'*len(fields)]
        for r in data.query("subset=='all' and dimension in ('all','stage','year')").itertuples():
            value={'all':'All','development':'2017–19','evaluation':'2021–23'}.get(r.value,r.value)
            family=r.family.replace('_',' ')
            text.append(f'| {value} | {family} | {r.n} | '+' | '.join(tag(r,k) for k in fields)+' |')
        text+=['']
    text+=['[Machine-readable counts and limits](audit/coverage.csv) · [Ibc minus each control](audit/gaps.csv) · [Common-stratum differences](audit/standardized_gaps.csv)']
    with (D/'COVERAGE.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(text)+'\n')
if __name__=='__main__':main()
