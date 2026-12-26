"""Paired inference on fixed predictions and comparator-identical evaluation sets."""
from uncertainty import paired,threadpool_limits,OUT,pd,np
from joblib import Parallel,delayed
CACHE=OUT/'pivot'


def one(name):
    d=pd.read_csv(CACHE/(name+'.csv'),float_precision='round_trip')
    res=[]
    with threadpool_limits(limits=1):
        if name.startswith('folds'):
            for ref in ('Superphot','prior_corrected','pair'):
                res+=paired(d,d.Fold.values,name,ref,['fusion_blend','physical_blend'])
        elif name=='chronological':
            for ref in ('B0.50','host'):
                res+=paired(d,d.Fold.values,name,ref,['fusion_blend','physical_blend'])
        elif name.startswith('binary'):
            for ref in ('spec_OANet_binary',name[7:]+'_blend_cal'):
                res+=paired(d,d.year.values,name,ref,['dual','all'])
            g=d[d.conditional.notna()]
            res+=paired(g,g.year.values,name+'_match','conditional',['dual','all'])
        elif name.startswith('matched'):
            for ref in ('pSNIbc','prior_corrected'):
                res+=paired(d,d.year.values,name,ref,['final','core'])
        elif name.startswith('queue'):
            for ref in ('base','routed','flat','no_z'):
                res+=paired(d,d.year.values,name,ref,['blind'] if ref=='no_z' else ['final'])
    return res


if __name__=='__main__':
    import sys
    survey='survey' in sys.argv
    jobs=['queue_ZTF','queue_ATLAS','matched_z','matched_noz'] if survey else [
        'folds_z','folds_noz','binary_spec','binary_none','chronological']
    data=Parallel(n_jobs=2)(delayed(one)(name) for name in jobs)
    pd.DataFrame(sum(data,[])).to_csv(CACHE/('survey_intervals.csv' if survey else 'intervals.csv'),index=False)
