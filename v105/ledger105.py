"""Metadata for exact post-fit equivalences and predefined eligibility constraints."""
from select105 import *
def main():
    out=[];counts=[]
    order=np.array(POL)
    for k in MASKS:
        with np.load(F/f"screen_{k:03}.npz") as data:
            pars=data["pars"];v=data["metrics"]
        # Identical learner/route, decision form, temperatures, pair of cuts and retention.
        # Different fitting sources may still lead to identical parameters.
        units=np.column_stack((order[:,[0,1,2,3,4,7]],pars[:,:4]))
        _,first,inv=np.unique(units,axis=0,return_index=True,return_inverse=True)
        ref=first[inv.ravel()]
        assert np.allclose(v,v[ref],equal_nan=True,atol=1.e-12,rtol=0)
        no=(pars[:,2:4]>1).all(1)
        row=pd.DataFrame(dict(mask=k,policy_id=np.arange(len(POL)),canonical_id=ref,
                        exact_parameter_duplicate=ref!=np.arange(len(POL)),no_positive_cutoff=no,
                        sparse_cutoff=pars[:,2],well_cutoff=pars[:,3],
                        borrowed_sparse=pars[:,4]>0,borrowed_well=pars[:,5]>0))
        out.append(row)
        counts.append(dict(mask=k,planned=len(POL),evaluated=len(pars),parameter_distinct=len(first),
                   redundant=len(pars)-len(first),no_positive_cutoff=sum(no),no_call_on_original=sum(v[:,0,I["TP"]]+v[:,0,I["FP"]]==0),
                   original=int(v[0,0,0]),original_Ibc=int(v[0,0,1]),added=int(v[0,2,0]),added_Ibc=int(v[0,2,1]),
                   archival_only=k!=130,blind_compatible=k==130))
    pd.concat(out).to_csv(R/"decision_equivalence.csv.gz",index=False,compression={"method":"gzip","compresslevel":2,"mtime":0})
    frame=pd.DataFrame(counts);frame.to_csv(R/"cell_counts.csv",index=False)
    print(frame[["planned","evaluated","parameter_distinct","redundant","no_positive_cutoff"]].sum())
if __name__=="__main__":main()
