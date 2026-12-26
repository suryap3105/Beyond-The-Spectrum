"""Support dated public object type evidence, keeping the original text available for checks."""
from archive_b import *
import html
def records(live):
    result=[]
    for yr in [2024,2023,2022,2021,2020,2019,2018]:
        url=f'https://www.rochesterastronomy.org/sn{yr}/upd{yr%100:02}.html'
        try:
            b=getfile(f'update{yr}',url,live)
        except (requests.RequestException,FileNotFoundError,AssertionError) as e:
            print(yr,'absent',str(e)[:85]);continue
        t=html.unescape(re.sub(r'<[^>]*>','',b.decode('latin1')))
        t=re.sub(r'\s+',' ',t)
        print(yr,len(t),t[t.find(str(yr)+'/'):][:480] if yr==2024 else t.count('Type Ic'),flush=True)
        for m in list(re.finditer(r'\b20(?:1[89]|2[0-4])[a-z]+\s*\(Type I[cbo]',t))[:2]:
            print(t[m.start()-48:m.end()+38],flush=True)
        time.sleep(.65 if live else 0)
if __name__=='__main__':records('live' in sys.argv)
