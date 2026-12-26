"""Create local reading lists only, no network client or retrieval."""
from work import *
def execute(out):
    folder=OUT/"sensitivity"
    priority=read(folder,"Ibc_priority")
    calls=read(folder,"actual_false_calls")
    high=read(folder,"high_scoring_controls")
    require(len(priority)==len(high)==30 and len(calls)==24,"Manual queue counts")
    def table(t):
        return tab("Rank|TNS parent|Survey ID|Type|Fold|Raw score|K list|Evidence notes",
            [(r.priority,f"[{r.parent}]({r.TNS})",f"[{r.oid}]({r.broker})",r.type,r.season,f"{r.score:.5f}",
             "Yes" if r.selected else "No",r.reason) for r in t.itertuples()])
    body=f"""
# Spectral review worklist · Surya

**Pending manual review.** This is an unblinded triage list of archived catalog assignments. No linked pages or spectra were retrieved. A match in an inventory does not confirm a physical classification. Links were built from the saved identifiers and have not been tested against the services.

For each case check identity and observation date first. Save the spectrum identifier, observing instrument, public provenance, coverage, signal quality and classification evidence. If possible assess the spectrum before inspecting the model score. Record uncertainty and disagreements separately. No catalog label or model decision changes through this worklist. Review priorities are evidence gaps, not estimated probabilities of misclassification. Surya is the sole reviewer. There is no independent adjudication.

## Thirty Ibc priorities

The matched set contains 51 Ibc. Start with missing inventory corroboration, missing classification times, fewer successful bands, fewer total band epochs, then parent ID. All classification dates are missing. [Source table](../sensitivity/Ibc_priority.csv)

{table(priority)}

## All 24 false calls at K = 10

These controls appear in the actual four-season B lists, sorted by descending raw score. A false call means disagreement with the recorded catalog target. The catalog could itself be wrong. [Source table](../sensitivity/actual_false_calls.csv)

{table(calls)}

## Thirty highest-scoring controls

This list gives the requested high-score context. It overlaps the actual list in {len(set(calls.parent)&set(high.parent))} parents. A control marked No is outside the seasonal K policy and must not be counted as a false call. Scores from different seasons can have different scales. [Source table](../sensitivity/high_scoring_controls.csv)

{table(high)}
"""
    write(out/"queue.md",body)
    ids=pd.concat([priority,calls,high]).drop_duplicates("parent")
    form=ids[["parent","oid","TNS","broker"]].copy()
    for col in ["review_date_utc","spectrum_ID","observation_UTC","instrument","provenance","identity_check","evidence","uncertainty","notes"]:
        form[col]=""
    form["review_status"]="Pending"
    save(out,"review_form",form)
    print("Pending",len(form),"unique development objects")
if __name__=="__main__":
    with run("reviewer") as out:execute(out)
