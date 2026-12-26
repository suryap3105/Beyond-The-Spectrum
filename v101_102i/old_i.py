"""Secondary lead search. Partial Rochester position-list matches, no claim of a complete census."""
from base_i import *
from scipy.spatial import cKDTree
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
def clean(s):return re.sub('[^a-z0-9]','',str(s).lower().removeprefix('sn'))
def historic(live):
    lock();v=pd.DataFrame(json.loads((D/'legacy.json').read_text())).set_index('id',drop=False)
    v['parent']=v.id.map(clean);v['hint']='';v['multi_id']=False
    v['prior']=veto(v)
    allpos=pd.concat([v,csv('frame'),csv('backfill'),csv('admission')])
    v['peer']=cKDTree(B.sky(allpos)).query(B.sky(v),2)[0][:,1]*206264.806<=3
    v['eligible']=~v.prior&~v.peer
    print(len(v),sum(v.eligible),' '.join(v.id[v.eligible])[:700],flush=True)
    db=defaultdict(list)
    for name in ['sne-2010-2014','sne-2015-2019']:
        data=json.loads(fetch('tree_'+name,'https://api.github.com/repos/astrocatalogs/'+name+'/git/trees/HEAD',dict(recursive='1'),live=live))
        assert not data['truncated']
        for row in data['tree']:
            if row['path'].endswith('.json'):db[clean(row['path'][:-5])].append((name,data['sha'],row['path']))
    def examine(o):
        row=v.loc[o];aliases=set([clean(o)]+[clean(x) for x in row.alias_list.split('|')])
        paths=sorted(set(q for a in aliases if a for q in db[a]))
        r=dict(id=o,paths=str(paths),g=0,r=0,labels='',error='')
        if len(paths)==1:
            repo,sha0,path=paths[0]
            try:
                data=next(iter(json.loads(fetch('archive_'+clean(o),'https://raw.githubusercontent.com/astrocatalogs/'+repo+'/'+sha0+'/'+quote(path),live=live)).values()))
                r['labels']='|'.join(s['value'] for s in data.get('claimedtype',[]))
                for b in 'gr':
                    r[b]=len({u['time'] for u in data.get('photometry',[]) if u.get('band') in [b,b+"'",'SDSS '+b] and 'upperlimit' not in u and 'magnitude' in u})
            except Exception as ex:r['error']=str(ex)[:120]
        if min(r['g'],r['r'])>=3:print(r['id'],r['labels'],r['g'],r['r'],flush=True)
        return r
    with ThreadPoolExecutor(3) as w:a=list(w.map(examine,v.index[v.eligible]))
    q=v.join(pd.DataFrame(a).set_index('id'));table(q,'legacy')
    print('matched',sum(q.paths.fillna('[]')!='[]'),'errors',sum(q.error.fillna('')!=''))
if __name__=='__main__':historic('live' in sys.argv)
