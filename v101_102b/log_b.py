"""Read explicitly date-stamped type entries. Never substitute the date of discovery."""
from archive_b import *
import html
def logs():
    rows=[]
    for f in sorted(S.glob('update*.gz')):
        t=html.unescape(re.sub(r'<[^>]*>','',gzip.decompress(f.read_bytes()).decode('latin1')))
        t=re.sub(r'\s+',' ',t)
        parts=re.split(r'\b(20(?:1[89]|2[0-4])/\d\d/\d\d)\b',t)
        for date,entry in zip(parts[1::2],parts[2::2]):
            if date[:4]!=f.stem[6:]:continue
            for obj,k in re.findall(r'\b(?:SN|AT)?(20(?:1[89]|2[0-4])[a-z]+)\s*\(Type ([A-Za-z0-9/ -]+)\)',entry):
                if obj[:4]<=date[:4]:rows.append([obj,date,'SN '+k.strip(),f.stem])
    q=pd.DataFrame(rows,columns=['parent','log_date','log_type','catalogue']).drop_duplicates().sort_values(['log_date','parent'])
    q['log_mjd']=(pd.to_datetime(q.log_date,format='%Y/%m/%d',errors='coerce')-pd.Timestamp('1858-11-17')).dt.days+1.
    q=q[q.log_mjd.le(END)]
    return q
def locations(live):
    for yr in range(2023,2017,-1):
        name='loc'+str(yr)
        try:b=getfile(name,f'https://www.rochesterastronomy.org/sn{yr}/snlocations.html',live)
        except (requests.RequestException,FileNotFoundError,AssertionError) as e:
            print(yr,'absent',str(e)[:75]);continue
        t=b.decode('latin1')
        l=next((s for s in t.splitlines() if re.search('>I[bc]<',s)),None)
        print(yr,len(t),str(l)[:320],flush=True)
        if live:time.sleep(.8)
if __name__=='__main__':
    locations('live' in sys.argv)
    q=logs();q.to_csv(R/'dated_log.csv',index=False)
    print(q.groupby('catalogue').size())
