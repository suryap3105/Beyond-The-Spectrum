"""One prospective study per release. No option to supply or backdate the clock."""
from frozen import HERE, Path, pd, np, load, dump, csv, sha, insist
import acquire as ac
import acquisition as legacy
import rotations as rot
import outcomes as stats
import seal
from common8 import baseline_check
from reserve7 import norm
import argparse

LABELS = legacy.LABEL + " reader_1_subtype reader_2_subtype adjudicated_subtype"
REVIEW = legacy.REVIEW + ["census_reconciled", "blinded_independent_readers", "adjudication_complete"]
REVIEW.remove("host_isolation")
REVIEW += ["natural_control_mix", "identity_review_complete", "host_clustering_checked"]
RECEIPTS = ["reviewer", "attestation_id", "prediction_sha256", "labels_sha256", "calibration_sha256", "registration_sha256"]
STRATA = ["survey", "cadence", "brightness", "night_coverage", "span_coverage", "filters", "i_tracking"]
TAXONOMY = {k: "Ibc" for k in stats.P["positive_minima"]} | stats.P["negative_types"] | {"unresolved": "unresolved"}
EVALUATED = ["calibration", "qualification"]


def flat(calls):
    return calls.set_axis(["|".join(c) for c in calls.columns], axis=1).reset_index()


def predict(plan, group, visits, coverage, source):
    if group == "development":
        ac.followup(plan, group, visits, coverage, source)
        return
    m, v, cov, curves, profile, ledger, frame = ac.followup(plan, group, visits, coverage, source)
    cal, digest = ac.calibration(plan) if group == "qualification" else (None, None)
    sources = ac.provenance(group)
    baseline_check(full=True)
    contract = rot.recipe()
    meta = m.set_index("oid", verify_integrity=True)
    rows = rot.generate(meta, curves)
    mean, single = rot.aggregate(rows, meta.index, contract)
    calls = flat(rot.decisions(mean, single, cal)) if cal else None
    insist(ac.provenance(group) == sources, "Concurrent enrollment or follow-up change")
    dest = ac.info(group) / "predictions"
    dest.mkdir()
    ac.save_followup(dest, v, cov, profile, ledger)
    csv(dest / "census.csv", frame)
    csv(dest / "rotations.csv", rows)
    csv(dest / "scores.csv", mean.reset_index())
    csv(dest / "single.csv", single.reset_index())
    dump(dest / "contract.json", contract)
    if cal:
        csv(dest / "calls.csv", calls)
        dump(dest / "thresholds.json", cal)
    dump(dest / "metadata.json", dict(cohort=group, sources=sources, calibration_sha256=digest,
                                       locked_mjd=ac.now()))
    legacy.seal(dest)


def table(path):
    return pd.read_csv(path, dtype={"oid": str, "parent": str}, keep_default_na=False, float_precision="round_trip")


def locked(plan, group):
    folder = ac.info(group) / "predictions"
    legacy.check(folder)
    meta = load(folder / "metadata.json")
    t = ac.now()
    windows = plan["windows"]
    insist(windows[group][1] + ac.HORIZON + ac.LAG <= meta["locked_mjd"] <= t, "Premature opening")
    if group == "calibration":
        insist(t < windows["qualification"][0], "Missed calibration deadline")
    ac.batches(ac.info(group) / "tracking")
    m = ac.roster(plan, group).set_index("oid", verify_integrity=True)
    ac.census(folder / "census.csv", m)
    cal, digest = ac.calibration(plan) if group == "qualification" else (None, None)
    insist(meta["cohort"] == group and meta["sources"] == ac.provenance(group) and
           meta["calibration_sha256"] == digest, "Membership, calibration or registration changed")
    contract = load(folder / "contract.json")
    mean, single = rot.aggregate(table(folder / "rotations.csv"), m.index, contract)
    for data, name in [(mean, "scores"), (single, "single")]:
        pd.testing.assert_frame_equal(data.reset_index(), table(folder / (name + ".csv")), check_exact=True, check_dtype=False)
    calls = None
    if cal:
        insist(load(folder / "thresholds.json") == cal, "Thresholds changed")
        calls = rot.decisions(mean, single, cal)
        pd.testing.assert_frame_equal(flat(calls), table(folder / "calls.csv"), check_exact=True)
    profile = table(folder / "profile.csv").set_index("oid", verify_integrity=True)
    insist(profile.index.equals(m.index) and profile.parent.equals(m.parent) and
           profile.followup.eq("complete").all(), "Unmatched or censored parents")
    return m, mean, calls, profile, digest


def verify_review(plan, review, folder, calibration):
    insist(set(review) == set(REVIEW + RECEIPTS) and all(review[k] is True for k in REVIEW), "Incomplete review")
    insist(review["reviewer"] == plan["reviewer"] and isinstance(review["attestation_id"], str) and
           norm(review["attestation_id"]) not in ac.reconcile.BAD, "Missing independent reviewer or receipt")
    insist(review["prediction_sha256"] == sha(folder / "lock.json") and
           review["calibration_sha256"] == calibration and
           review["registration_sha256"] == sha(ac.LIVE / "registration/lock.json"), "External deposit mismatch")
    import re
    insist(isinstance(review["labels_sha256"], str) and re.fullmatch("[0-9a-f]{64}", review["labels_sha256"]), "Missing label digest")


def adjudicate(m, labels, t):
    z = labels.set_index("oid", verify_integrity=True)
    insist(set(m.index) == set(z.index), "Keep every enrolled parent")
    z = z.loc[m.index]
    insist(z.parent.equals(m.parent) and z.subtype.map(TAXONOMY).eq(z.truth).all(), "Wrong parent or inconsistent taxonomy")
    a, b, final = z.reader_1_subtype, z.reader_2_subtype, z.adjudicated_subtype
    insist(a.isin(TAXONOMY).all() and b.isin(TAXONOMY).all(), "Missing independent interpretation")
    same = a.eq(b)
    insist((same & final.eq("not_required") & z.subtype.eq(a) |
           ~same & final.isin(TAXONOMY) & z.subtype.eq(final)).all(), "Adjudication missing or inconsistent")
    known = z.truth.ne("unresolved")
    insist((z.loc[~known, ["spectroscopic_status", "label_review_status"]] == "unresolved").all().all(), "Unresolved status")
    r = z[known]
    if len(r):
        times = ac.dates(r.classification_date)
        insist(times.gt(m.loc[r.index, "registered"]).all() and times.le(t).all(), "Invalid classification date")
        insist(r.spectroscopic_status.eq("confirmed").all() and r.label_review_status.eq("verified").all(), "Independent spectroscopy required")
        insist(pd.to_numeric(r.classification_confidence).between(0, 1).all(), "Invalid classification confidence")
        for col in ["classification_source", "spectroscopic_source"]:
            insist(not r[col].map(norm).isin(ac.reconcile.BAD).any(), "Missing " + col)
    redshift = pd.to_numeric(z.loc[z.redshift != "unknown", "redshift"])
    insist(np.isfinite(redshift).all() and redshift.gt(-1).all(), "Invalid redshift")
    return z


def report(out, z, mean, calls, profile):
    valid = z.truth.ne("unresolved")
    q = z.loc[valid].join(profile[["host_key", "host_status"]])
    insist(q.host_key.notna().all(), "Missing host grouping")
    metrics = stats.evaluate(q, calls.loc[valid], stats.populations(q))
    csv(out / "outcomes.csv", metrics)
    strat = []
    for col in STRATA:
        for value in sorted(profile[col].unique()):
            strat.append((col + "=" + str(value), profile.loc[valid, col].eq(value)))
    for sub in stats.P["negative_types"]:
        strat.append(("control=" + sub, q.truth.eq("Ibc") | q.subtype.eq(sub)))
    primary = calls.loc[valid, [("independent_five_rotation", "binding", k) for k in "AB"]]
    csv(out / "strata.csv", stats.evaluate(q, primary, strat))
    # Keep the pre-label decisions for every parent. Unknowns never count toward gains or losses.
    flags = z[["parent", "truth", "subtype"]].join(calls["independent_five_rotation", "binding"][["A", "B"]])
    flags["transition"] = np.select([~valid, flags.B & ~flags.A, flags.A & ~flags.B, flags.A],
                                    ["unresolved", "B_only", "H_only", "both"], default="neither")
    csv(out / "paired.csv", flags.reset_index())
    result = stats.gate(q, mean.loc[valid], metrics, bool(valid.all()))
    result.update(enrolled=len(z), unresolved=int((~valid).sum()), V11="closed",
                  host_blocks=q.host_key.nunique(), unknown_hosts=int(q.host_status.eq("unresolved").sum()))
    dump(out / "decision.json", result)


def evaluate(plan, group, labels, review_path):
    insist(group in EVALUATED, "No development outcomes")
    f = ac.info(group)
    folder = f / "predictions"
    out = f / "outcome"
    insist(not out.exists(), "Opening already consumed")
    m, mean, calls, profile, digest = locked(plan, group)
    review = load(review_path)
    verify_review(plan, review, folder, digest)
    out.mkdir()
    t = ac.now()
    dump(out / "opening.json", dict(opened=t, review=review))
    insist(sha(labels) == review["labels_sha256"], "Label receipt mismatch")
    z = adjudicate(m, ac.read(labels, LABELS), t)
    insist(sha(labels) == review["labels_sha256"], "Labels changed")
    legacy.check(folder)
    verify_review(plan, review, folder, digest)
    csv(out / "reviewed.csv", z.reset_index())
    ledger = pd.read_csv(folder / "ledger.csv", dtype=str, keep_default_na=False).set_index("oid").loc[m.index]
    for key in z.columns.intersection(ledger.columns):
        ledger[key] = z[key]
    ledger["followup_complete_90d"] = True
    ledger["qualification_eligibility"] = "excluded"
    if group == "calibration":
        ready = (not z.truth.eq("unresolved").any() and z.truth.ne("Ibc").sum() >= stats.P["minimum_calibration_negatives"]
                 and z.truth.eq("Ibc").sum() >= stats.P["minimum_calibration_ibc"])
        if ready:
            cal = rot.calibrate(z.assign(cohort=group), mean, load(folder / "contract.json"))
            stamp = ac.now()
            insist(stamp < plan["windows"]["qualification"][0], "Calibration expired")
            cal.update(locked_mjd=stamp, prediction_sha256=review["prediction_sha256"])
            dump(out / "thresholds.json", cal)
        dump(out / "decision.json", dict(status="CALIBRATED" if ready else "INCOMPLETE", automatic_promotion=False))
    else:
        report(out, z, mean, calls, profile)
        if load(out / "decision.json")["pass_for_external_review"]:
            ledger["qualification_eligibility"] = "pending_external_review"
    legacy.dashboard(out, ledger.reset_index())
    legacy.seal(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action, args in {"register": "plan exclusions", "enroll": "events", "track": "visits coverage",
                         "score": "visits coverage census", "evaluate": "labels review"}.items():
        op = commands.add_parser(action)
        if action != "register":
            op.add_argument("group", choices=EVALUATED if action == "evaluate" else ac.GROUPS)
        for field in args.split():
            op.add_argument(field, type=Path)
        if action == "enroll":
            op.add_argument("--identities", type=Path)
    opts = vars(parser.parse_args())
    action = opts.pop("command")
    release = seal.check()
    if action == "register":
        ac.register(opts["plan"], opts["exclusions"], release)
        target = ac.LIVE / "registration"
    else:
        plan = ac.registration(release)
        group = opts.pop("group")
        dispatch = {"enroll": ac.enroll, "track": ac.followup, "score": predict, "evaluate": evaluate}
        dispatch[action](plan, group, *opts.values())
        target = ac.info(group) / {"enroll": "enroll", "track": "tracking", "score": "predictions", "evaluate": "outcome"}[action]
        if action in ("enroll", "track"):
            target = ac.batches(target)[-1]
    print(target, sha(target / "lock.json"))


if __name__ == "__main__":
    main()
