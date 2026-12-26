"""Planning arithmetic only. No scientific predictions, actual labels or reserve access."""
from pathlib import Path
from math import floor
from scipy.stats import beta,binomtest,binom
ROOT=Path(__file__).resolve().parent
prior=.083
target=.7

def ppv(tpr,fpr):
    return prior*tpr/(prior*tpr+(1-prior)*fpr)
def exact(k,n):
    return beta.ppf(.025,k,n-k+1),beta.ppf(.975,k+1,n-k)
def build():
    neg=2200
    cap=floor(neg*32/1410)
    cert=max(i for i in range(cap+1) if beta.ppf(.95,i+1,neg-i)<32/1410)
    lines=["# Planning the independent sample","",
      "These are binomial illustrations for a fixed decision rule, independent parents and complete ascertainment. They use no study labels. The registered minimum composition remains unchanged.",
      "","## What a branch of 30 can establish","",
      "At a hypothetical recall of one third, the following exact two-sided 95% intervals show the uncertainty for one branch. They do not adjust for comparisons across branches.","",
      "| Confirmed parents | Detected | Recall interval |","|---:|---:|---:|"]
    for n in [15,30,60,90,150,300]:
        lo,hi=exact(n//3,n)
        lines.append(f"| {n} | {n//3} | {lo:.1%} to {hi:.1%} |")
    lines+=["","## How precision constrains false alerts","",
      f"For {neg:,} representative negatives, the nominal binding allowance is {cap} false positives. At most {cert} put the one-sided 95% exact upper bound below the binding rate. The latter is a diagnostic of sampling precision, separate from the count gate. A 70% standardized precision target at an 8.3% prior can be tighter still. The allowed FPR is no greater than 0.083 × recall × 0.30 divided by 0.917 × 0.70.","",
      "| TP per 100 Ibc | Upper FP count meeting both point targets | Standardized precision at that count |","|---:|---:|---:|"]
    for tp in [15,20,25,30,33,35,40,45,50,60]:
        recall=tp/100
        fp=min(cap,floor(neg*prior*recall*(1-target)/((1-prior)*target)))
        assert ppv(recall,fp/neg)>=target and (fp==cap or ppv(recall,(fp+1)/neg)<target)
        lines.append(f"| {tp} | {fp} | {ppv(recall,fp/neg):.2%} |")
    wins=next(i for i in range(1,100) if binomtest(i,i).pvalue<.05)
    lines+=["","## Independent paired gains","",
        f"With zero H losses, {wins} new detections give a two-sided exact sign-test p of {binomtest(wins,wins).pvalue:.5f}. If the true extra-detection probability were 2/45 with zero losses, the probability of at least that many gains is {binom.sf(wins-1,100,2/45):.1%} for 100 Ibc and {binom.sf(wins-1,177,2/45):.1%} for 177. This hypothetical probability refers to one endpoint only. It does not establish power for the full qualification rule.",
        "", "Choose window duration using an independently documented discovery rate before registration. The operating budget, ordinary subtype coverage, and precision all matter. Do not stop at a favorable observed gain or top up a group by choosing known labels."]
    return "\n".join(lines)+"\n"
if __name__=="__main__":
    p=ROOT/"precision.md"
    doc=build()
    if p.exists():assert p.read_text(encoding="utf8")==doc
    else:
        with p.open("x",encoding="utf8") as f:f.write(doc)
