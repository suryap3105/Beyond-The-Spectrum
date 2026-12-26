"""Secondary diagnostic for the precision of the identity screen."""
from base_i import *
from acquire_h import E
def run():
    v=csv('admission').fillna('').set_index('id')
    h=E.C.prior(v);columns=['veto','hit_protected','hit_v97','hit_archive','hit_other','hit_earlier','peer','taxonomy_hold','hold','known','earlier_index','previous_alias','prior_BC','other_roster']
    for j in [R/'v101_102d_replication/results',R/'v101_102e/results',H]:
        f=pd.read_csv(j/'exclusions.csv.gz')
        h[j.parent.name+j.name]=B.veto(v,f)|B.veto(v.assign(parent=v.alias_list),f);columns.append(j.parent.name+j.name)
    print(h[columns].T.to_string(),flush=True);table(h[columns].reset_index(),'reasons')
if __name__=='__main__':run()
