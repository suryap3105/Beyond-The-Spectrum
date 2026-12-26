"""Close the independent evidence queue. Catalogue evidence is never a measured broker receipt."""
from registry_c import *
def main():
    e=df(R/'reconciled.csv')
    b=df(OLD/'blind_sample.csv').set_index('oid')
    un=e[e.previous_status.eq('unconfirmed')].copy()
    a=df(OLD/'admission.csv').loc[un.index]
    assert a.draw.all() and len(un)==151 and not un.has_subtype.any()
    un['probability']=b[b.index.isin(un.index)].probability
    assert np.allclose(un.probability,240/5152)
    un['action']='exclude_unknown';un['training_allowed']=False
    un['classification_receipt_mjd']=np.nan;un['first_alert_receipt_mjd']=np.nan
    un=un.join(a[['trigger','year','ra','dec','field','alias_list','full_both','full_pairs','full_repeat']])
    un.to_csv(R/'recovery.csv')
    g=df(R/'corrected.csv')
    g[~g.delayed&g.role.eq('train')].to_csv(R/'primary_training.csv')
    g[~g.delayed].to_csv(R/'primary.csv')
    g[g.delayed].to_csv(R/'delayed.csv')
    z=df(R/'new_ledger.csv')
    j=z.status.eq('manual_review');assert j.sum()==1
    k=z.index[j][0];v=z.loc[k];cert=json.loads((P/'control.json').read_text())
    assert k==cert['object_id'] and v.parent==cert['parent'] and v.type==cert['type']
    when=pd.to_datetime([cert['spectrum_utc'],cert['classification_report_utc']],utc=True).to_julian_date().to_numpy()-2400000.5
    assert v.trigger<when[0]<when[1]<END and v.trigger+90<=END and when[1]-v.trigger<181
    assert not v.block and not v.previous and v.timely and v.usable
    L.R=R;F.S=S/'tap';x=df(R/'requests.csv')
    m=L.retrieve(x,False);t,d,f=V.catalogue(x,m)
    w=V.matrix(d[d.oid==k])
    ex=V.unique(w,V.matrix(f[f.oid==k]))
    a=V.merge(w,ex);l=V.limits(m,t).get(k,np.empty((0,3)))
    assert B.usable(w) and abs(w[0,0]-v.trigger)<1e-6 and a[-1,0]<=v.trigger+90
    quality=K.V.qd(w)
    z.loc[k,'status']='control_well' if quality else 'control_sparse'
    z.loc[k,['base','full','pairs','report_mjd','spectrum_mjd']]=[len(w),len(a),len(V.pairs(a,v.MWEBV)),when[1],when[0]]
    z['training_allowed']=False;z['classification_receipt_mjd']=np.nan;z['first_alert_receipt_mjd']=np.nan
    z.to_csv(R/'independent.csv')
    U.write(R/'control.npz',ids=np.array([k]),base=w,full=a,limits=l)
    print(pd.crosstab(z.status,z.truth));print(z.loc[k,['base','full','pairs']])
    print('Unconfirmed',len(un),sum(un.full_both),sum(un.full_pairs>0),sum(un.full_repeat))
if __name__=='__main__':main()
