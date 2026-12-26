from palomar_h import *
def run():
    rows=[]
    for line in content('broad.src','V3_ptfIcBl_JS.tex'):
        u=[s.strip() for s in line.split('&')]
        if len(u)<5 or ':' not in u[1] or ':' not in u[2]:continue
        m=re.match(r'^i?PTF(\d{2}[a-z]+)',u[0])
        if not m:continue
        k=m[1];pos=coord(u[1:3]);o='iptf'+k if int(k[:2])>=13 else 'ptf'+k
        rows.append(dict(id=o,parent=o,ra=pos[0],dec=pos[1],alias_list='ptf'+k+'|iptf'+k+'|'+k,type='Ic-BL'))
    v=pd.DataFrame(rows);assert v.id.is_unique
    v['prior']=check_frame(v)
    for name in ['palomar_frame','supplement_frame','supplement']:
        old=csv(name);old['aliases']=old.alias_list+'|'+old.parent
        v['prior']|=B.veto(v,old)|B.veto(v.assign(parent=v.alias_list),old)
    table(v,'broad_frame')
    print(v[v.id.isin(['iptf16asu','iptf17cw'])].to_string(index=False));print('Screened',len(v),'previous',v.prior.sum())
if __name__=='__main__':
    if 'live' in sys.argv:grab({'cw.src':'https://arxiv.org/src/1706.00045','asu.src':'https://arxiv.org/src/1706.05018'},'broad_papers.json')
    run()
