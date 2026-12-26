from repair.common import *
if __name__=='__main__':
    with threadpool_limits(limits=1):
        p,v=matrices()
        for s in ['ATLAS','ZTF']:
            tr,val=split(p,s,2020)
            for i,(a,b) in enumerate([*cv(tr,p.y),(tr,val)]):
                print(s,i,len(a),len(b),flush=True)
                tables=targets(p,v,a,b)
                save(pd.concat(tables).reset_index(),Q/f'{s}_{i}.csv')
