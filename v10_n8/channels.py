"""Counterfactual scoring of frozen terms only. No gate or classifier optimization."""
from common8 import *
from endpoints import rank_metrics,operating
from offsets7 import components,cols
from scipy.special import logit

def gate(a):
    cc=(a.sn3.ge(2)&a.nights.ge(2)).astype(float)
    colour=a.pairs.gt(0)&a.err.le(.25)&a.color.notna()
    peak=a.r_rise_t.ge(2)&a.r_fade_t.ge(2)&a.r_n.ge(3)
    return cc.values, (colour.astype(float)+peak.astype(float)+a.r_dm15.notna().astype(float)).values/3

def blocks(c,a):
    terms={name:c[:,i] for i,name in enumerate(cols)}
    cc=terms["cc_logit"]+terms["cc_unc"]
    env=(terms["env_logit"]+terms["env_unc"]+terms["colour"]*a.color.notna().values+
         terms["fade"]*(a.r_fade_t.gt(0)&a.r_n.ge(2)).values)
    total=c.sum(1)
    rel=total-cc-env
    return cc,env,rel,total

def variants(h,c,a):
    cc,env,rel,total=blocks(c,a)
    gc,ge=gate(a)
    clipped=lambda v:.5*np.clip(v,-3,3)
    adj=clipped(total)
    # Gating acts on already bounded increments, reducing their magnitude.
    r=(gc+ge)*.5
    offsets={"H":np.zeros(len(h)),"B":adj,"H_CC":clipped(cc),"H_env":clipped(env),"H_reliability":clipped(rel),
        "omit_CC":clipped(env+rel),"omit_env":clipped(cc+rel),"omit_reliability":clipped(cc+env),
        "B_plus_CC":clipped(total+cc),"B_plus_env":clipped(total+env),"B_gate":r*adj,
        "B_gate_both":np.clip(r*adj+gc*clipped(cc)+ge*clipped(env),-1.5,1.5),
        "H_gated_channels":clipped(gc*cc+ge*env)}
    return pd.DataFrame({k:h+v for k,v in offsets.items()},index=a.index)

def run():
    baseline_check()
    p,negative,pan=populations()
    a=features().loc[p.index]
    z=scores().loc[p.index]
    dev=p.role.eq("crossfit").values
    ext=p.role.eq("external").values
    y=pan["development"].truth.eq("Ibc")
    agg=None;inner={};seen=np.zeros(len(p),int)
    assert cols==load(BASE/"configuration/feature_schema.json")["B_terms"]
    for seed,k,j,tr,te,h,c,inside,params,usable in components(nested=True):
        v=variants(h,c,a.iloc[te])
        if agg is None:agg=pd.DataFrame(0.,index=p.index,columns=v.columns)
        agg.iloc[te]+=v.values*np.where(ext[te],1/100,1/20)[:,None]
        seen[te]+=1
        if j<4:
            assert dev[tr].all() and not set(tr)&set(te)
            part=p.iloc[tr]
            assert (part.fold==k).all() and part.outer.ne(j).all()
            if (k,j) not in inner:inner[k,j]=np.zeros(len(tr))
            inner[k,j]+=inside/20
    assert np.array_equal(seen,np.where(ext,100,20))
    np.testing.assert_allclose(agg[["H","B"]].values,z[["A","B"]].values,atol=1e-7)
    agg[["H","B"]]=z[["A","B"]].values
    inner_rows=[]
    for (k,j),b in inner.items():
        member=p.index[dev&p.fold.eq(k)&p.outer.ne(j)]
        h=z.loc[member,"A"].values
        gc,ge=gate(a.loc[member])
        for u in range(3):
            te=member[p.loc[member,"inner"].eq(u)]
            tr=member.difference(te)
            outer=p.index[dev&p.fold.eq(k)&p.outer.eq(j)]
            assert set(tr).isdisjoint(te) and not set(tr.union(te))&set(outer)
            for m,v in [("H",h),("B",b),("B_gate",h+.5*(gc+ge)*(b-h))]:
                s=pd.Series(v,index=member)
                evalq=pan["development"].loc[te]
                inner_rows.append(dict(rotation=k,block=j,inner=u,model=m,train_n=len(tr),test_n=len(te),outer_n=len(outer),
                       test_parents=" ".join(evalq.parent),**rank_metrics(evalq,s.loc[te])))
    csv(OUT/"inner_channels.csv",inner_rows)
    csv(OUT/"channel_scores.csv.gz",agg.reset_index())
    summary=[];examples=[]
    for panel in ["development","chronological"]:
        q=pan[panel]
        y=q.truth.eq("Ibc").values
        v=agg.loc[q.index]
        h=ranked(v.H.values,y,"binding")
        b=ranked(v.B.values,y,"binding")
        base=rank_metrics(q,v.H)
        for model in v:
            m=rank_metrics(q,v[model])
            call=ranked(v[model].values,y,"binding")
            diagnostic=ranked(v[model].values,y,"strict")
            threshold_cut=threshold(agg.loc[negative,model].values,"binding")
            fixed=v[model].values>threshold_cut
            ref=v.H.values>cuts()["A"]["binding"]
            result=operating(y,fixed,ref)
            summary.append(dict(panel=panel,model=model,**m,delta_pAUC=m["pAUC"]-base["pAUC"],delta_AP083=m["AP083"]-base["AP083"],
                rank_TP=sum(call&y),rank_FP=sum(call&~y),lost_rank_H=sum(y&~call&h),strict_TP=sum(y&diagnostic),
                retained_B_gains=sum(y&b&~h&call),fixed_cut=threshold_cut,**result))
            if panel=="development":
                for oid in q.index[y&b&~h]:
                    i=q.index.get_loc(oid)
                    examples.append(dict(oid=oid,parent=q.at[oid,"parent"],model=model,score=v.at[oid,model],
                         rank_call=call[i],fixed_call=fixed[i],gate_env=gate(a.loc[[oid]])[1][0]))
    result=pd.DataFrame(summary)
    csv(OUT/"channel_contrasts.csv",result)
    csv(OUT/"channel_recoveries.csv",examples)
    for panel in ["development","chronological"]:
        for arm,ref in [("H","A"),("B","B")]:
            assert result.query("panel==@panel and model==@arm").fixed_cut.item()==cuts()[ref]["binding"]
    devres=result.query("panel=='development'")
    chrono=result.query("panel=='chronological'")
    compare=["H","B","B_plus_CC","B_plus_env","B_gate","B_gate_both","H_gated_channels"]
    report=["# Evidence-specific residual checks","",
        "This is a no-new-training counterfactual analysis. It replays the archived cross-fitted B algorithm and its exact draws. No new classifier, learned gate or coefficient sweep was run. The outer blocks contain each development parent once. The three inner held-out groups inside each outer training set check B and its fixed reliability transform. These inner rows overlap across blocks and never increase sample size. The 295 cutoff negatives are disjoint from the sparse development evaluation.","",
        "## Marginal and joint evidence","",
        "H_CC uses the frozen core-collapse logit and ambiguity terms. H_env uses the envelope logit, ambiguity, measured colour and supported fade. H_reliability receives the remainder, including the intercept and missing-value defaults. B is the clipped joint offset. The omission rows remove one block before reapplying clipping. Deltas subtract H. Correlated inputs, the forest’s shared features and clipping preclude causal or independent-channel interpretations.","",
        mdtable(devres[["model","AP083","delta_AP083","pAUC","delta_pAUC","rank_TP","lost_rank_H","retained_B_gains","strict_TP"]]),
        "","## Fixed evidence gates","",
        "CC support requires two nights and two detections. Envelope support is the fraction of three checks passed, covering precise colour, observations on both sides of the sampled peak and bracketed r decline. B_gate scales the bounded B adjustment by the mean support. B_gate_both also adds the two support-weighted channel offsets. H_gated_channels omits the legacy reliability remainder. The plus arms add an existing linear term block again as a contrast. They do not estimate new coefficients. No unsupported measurement is fabricated.","",
        "Original cutoffs remain exact for H and B. Experimental contrasts use the same frozen negative cohort and budget rule, never a cutoff chosen from either evaluation panel. TP and FP in the next table are fixed. The paired interval concerns the TP difference against H.","",
        mdtable(result[result.model.isin(compare)][["panel","model","pAUC","TP","FP","gain","lost","deltaTP_low","deltaTP_high"]]),
        "","The three original recoveries were selected retrospectively. Their retention is a diagnostic only. No contrast is promoted. The old chronology cannot validate a learned gate and contains no ordinary Ib/Ic. A learned comparison needs newly acquired development parents and a separately registered test.",
        "","[Inner diagnostics](inner_channels.csv) · [All contrasts](channel_contrasts.csv) · [Recovery identities](channel_recoveries.csv) · [Scores](channel_scores.csv.gz)"]
    write(OUT/"evidence_channels.md","\n".join(report))
    print(result[result.model.isin(compare)][["panel","model","rank_TP","TP","FP","retained_B_gains"]].to_string(index=False))
if __name__=="__main__":run()
