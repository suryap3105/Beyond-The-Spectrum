"""Prospective metadata and follow-up only. No outcome inputs in this module."""
from frozen import HERE, pd, np, load, csv, dump, sha, digests, insist
from outcomes import P
from rotations import recipe
import acquisition as legacy
import reconcile
from reserve7 import norm
import time
import csv as csvlib

LIVE = HERE / "study"
GROUPS = P["cohorts"]
ROLES = ["reviewer", "reader_1", "reader_2", "adjudicator"]
COVERAGE = "oid through_mjd source_receipt"
CENSUS = "source_event_id disposition reason"
IDENTITIES = "oid match_id reference_mjd ruling evidence_id"
EXCLUSIONS = {"duplicate", "prior_identity", "unresolved_identity",
              "outside_window", "already_classified", "failed_stream_quality"}
HORIZON = P["followup_days"]
LAG = P["delay_days"]


def now():
    return 40587 + time.time() / 86400


def read(path, schema):
    # Exact columns, literal identifiers, round-trip float conversion even near a day boundary.
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csvlib.reader(stream, strict=True)
        header = next(rows, [])
        insist(sorted(header) == sorted(schema.split()), "Unexpected fields")
        records = list(rows)
    insist(records and all(len(row) == len(header) for row in records), "Empty or ragged CSV")
    d = pd.DataFrame(records, columns=header)
    for key in d:
        if key == "host_id":
            d[key] = d[key].replace("", "unresolved")
        insist(d[key].str.strip().eq(d[key]).all() and (key == "aliases" or d[key].ne("").all()), "Invalid " + key)
        if key in "ra dec trigger ebv mjd band flux sigma through_mjd".split():
            d[key] = d[key].map(float)
            insist(np.isfinite(d[key]).all(), "Nonfinite " + key)
    return d[schema.split()]


def dates(values):
    insist(values.str.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+]00:00)").all(), "Use ISO UTC timestamps")
    return legacy.mjd(values)


def validate(plan, t):
    fields = {"windows", "reviewer", "registration_id", "source_policy_id"}
    insist(set(plan) == fields | set(ROLES) | {"control_sampling"} and
           plan["control_sampling"] == P["control_sampling"], "Require full consecutive unweighted intake")
    legacy.validate_plan({k: plan[k] for k in fields}, t)
    for key in set(plan) - {"windows"}:
        value = plan[key]
        insist(isinstance(value, str) and value.strip() == value and norm(value) not in reconcile.BAD, "Missing " + key)
    insist(len({norm(plan[k]) for k in ROLES}) == len(ROLES), "Require independent reviewers")
    w = plan["windows"]
    insist(w["development"][0] >= P["earliest_mjd"] and
           w["qualification"][0] > w["calibration"][1] + HORIZON + LAG, "Allow time for independent calibration")


def register(plan_path, exclusions, release):
    insist(not LIVE.exists(), "Already registered")
    plan = load(plan_path)
    x = read(exclusions, legacy.ID)
    insist(x.ra.between(0, 360, inclusive="left").all() and x.dec.between(-90, 90).all(), "Invalid exclusion positions")
    t = now()
    validate(plan, t)
    LIVE.mkdir()
    f = LIVE / "registration"
    csv(f / "exclusions.csv", x)
    dump(f / "registration.json", dict(plan=plan, registered=t, release=release))
    legacy.seal(f)


def registration(release):
    f = LIVE / "registration"
    legacy.check(f)
    info = load(f / "registration.json")
    insist(info["release"] == release, "Different release")
    validate(info["plan"], info["registered"])
    return info["plan"]


def info(group):
    insist(group in GROUPS, "Unregistered cohort")
    return LIVE / group


def locks(folder):
    return digests(folder.glob("*/lock.json"), LIVE)


def batches(folder):
    paths = sorted(folder.glob("*"))
    for i, path in enumerate(paths, 1):
        insist(path.name == f"{i:06d}", "Missing snapshot")
        legacy.check(path)
        prev = sha(paths[i-2] / "lock.json") if i > 1 else None
        insist(load(path / "receipt.json")["previous"] == prev, "Prior batch changed")
    return paths


def append(folder, history, t):
    f = folder / f"{len(history) + 1:06d}"
    f.mkdir(parents=True)
    dump(f / "receipt.json", dict(mjd=t, previous=sha(history[-1] / "lock.json") if history else None,
                                  registration=sha(LIVE / "registration/lock.json")))
    return f


def eligible(d, plan, group, t):
    lo, hi = plan["windows"][group]
    insist(lo <= t < hi and lo >= P["earliest_mjd"], "Enrollment closed")
    insist(d.survey.eq(P["scope"]).all() and d.unclassified.eq("1").all(), "Require unclassified ZTF discoveries")
    insist(d.trigger.between(lo, t).all() and dates(d.discovery_date).between(lo, t).all(), "Discovery or trigger outside window")


def roster(plan, group, incoming=None, decisions=None):
    parts = []
    reviews = [] if decisions is None else [decisions]
    for g in GROUPS:
        for f in batches(info(g) / "enroll"):
            receipt = load(f / "receipt.json")
            insist(receipt["registration"] == sha(LIVE / "registration/lock.json"), "Wrong enrollment plan")
            d = read(f / "events.csv", legacy.EVENT)
            if (f / "identities.csv").exists():
                reviews.append(read(f / "identities.csv", IDENTITIES))
            eligible(d, plan, g, receipt["mjd"])
            parts.append(d.assign(cohort=g, registered=receipt["mjd"]))
    if incoming is not None:
        parts.append(incoming)
    insist(parts, "No enrollment")
    combined = pd.concat(parts, ignore_index=True)
    prior = pd.concat([reconcile.archive(), reconcile.development_exclusions(),
                       read(LIVE / "registration/exclusions.csv", legacy.ID)], ignore_index=True)
    reconcile.reconcile(combined, prior, pd.concat(reviews, ignore_index=True) if reviews else None)
    d = combined.loc[combined.cohort == group].reset_index(drop=True)
    insist(len(d), "Empty cohort")
    return d


def provenance(group):
    f = info(group)
    return dict(registration=sha(LIVE / "registration/lock.json"),
                enroll=locks(f / "enroll"), tracking=locks(f / "tracking"))


def calibration(plan):
    f = info("calibration")
    for stage in ["outcome", "predictions"]:
        legacy.check(f / stage)
    batches(f / "enroll")
    batches(f / "tracking")
    meta = load(f / "predictions/metadata.json")
    insist(meta["cohort"] == "calibration" and meta["sources"] == provenance("calibration"), "Calibration membership changed")
    insist(load(f / "outcome/decision.json")["status"] == "CALIBRATED", "Incomplete calibration")
    result = load(f / "outcome/thresholds.json")
    insist(result["contract"] == recipe() and result["source"] == "calibration" and
           result["prediction_sha256"] == sha(f / "predictions/lock.json") and
           meta["locked_mjd"] <= result["locked_mjd"] < plan["windows"]["qualification"][0], "Invalid calibration provenance")
    return result, sha(f / "outcome/lock.json")


def enroll(plan, group, events, identities=None):
    f = info(group)
    lo, hi = plan["windows"][group]
    insist(lo <= now() < hi and not (f / "predictions").exists(), "Enrollment closed")
    if group == "qualification":
        calibration(plan)
    d = read(events, legacy.EVENT)
    t = now()
    eligible(d, plan, group, t)
    incoming = d.assign(cohort=group, registered=t)
    reviews = read(identities, IDENTITIES) if identities is not None else None
    if reviews is not None:
        insist(reviews.oid.isin(d.oid).all(), "Decision must identify an incoming discovery")
    roster(plan, group, incoming, reviews)
    history = batches(f / "enroll")
    dest = append(f / "enroll", history, t)
    csv(dest / "events.csv", d)
    if reviews is not None:
        csv(dest / "identities.csv", reviews)
    csv(dest / "event_registry.csv", legacy.registry(incoming))
    legacy.seal(dest)


def census(path, roster):
    z = read(path, CENSUS)
    included = z.disposition.eq("included") & z.reason.eq("eligible")
    excluded = z.disposition.eq("excluded") & z.reason.isin(EXCLUSIONS)
    keys = z.source_event_id.map(norm)
    insist(keys.is_unique and not keys.isin(reconcile.BAD).any() and (included | excluded).all() and
           set(z.loc[included, "source_event_id"]) == set(roster.source_event_id), "Unreconciled discovery census")
    return z


def profile(m, v, end, t):
    cfg = P["reporting"]
    out = []
    for oid, g in v.groupby("oid"):
        det = g[g.band != 2]
        nights = np.unique(np.floor(det.mjd))
        gap = float(np.diff(nights).mean()) if len(nights) > 1 else np.nan
        peak = 27.5 - 2.5 * np.log10(det.flux.max())
        span = det.mjd.max() - det.mjd.min()
        out.append(dict(oid=oid, nights=len(nights), span_days=span, peak_mag_proxy=peak, mean_gap_days=gap,
                        cadence="single" if np.isnan(gap) else ("dense" if gap <= cfg["mean_gap_days_split"] else "sparse"),
                        brightness="bright" if peak <= cfg["peak_magnitude_split"] else "faint",
                        night_coverage="high" if len(nights) >= cfg["nights_split"] else "low",
                        span_coverage="long" if span >= cfg["span_days_split"] else "short",
                        filters="g+r" if det.band.nunique() == 2 else ("g" if det.band.iloc[0] == 0 else "r"),
                        i_tracking="present" if g.band.eq(2).any() else "absent"))
    d = m[["oid", "parent", "survey", "trigger"]].merge(pd.DataFrame(out), on="oid", validate="one_to_one")
    d["host_key"] = [reconcile.host_key(h, p) for h, p in zip(m.host_id, m.parent)]
    d["host_status"] = np.where(d.host_key.str.startswith("single:"), "unresolved", "resolved")
    d["through_mjd"] = d.oid.map(end)
    d["due_mjd"] = d.trigger + HORIZON + LAG
    d["followup"] = np.select([t < d.due_mjd, d.through_mjd < d.trigger + HORIZON],
                               ["pending", "overdue"], default="complete")
    return d


def followup(plan, group, visits, coverage, source=None):
    f = info(group)
    t = now()
    lo, hi = plan["windows"][group]
    insist(t >= lo and not (f / "predictions").exists(), "Window not started or predictions sealed")
    if group == "calibration":
        insist(t < plan["windows"]["qualification"][0], "Calibration expired")
    if group == "qualification":
        calibration(plan)
    m = roster(plan, group)
    vis = read(visits, legacy.VISIT)
    curves = legacy.visit_inputs(m, vis, t)
    cov = read(coverage, COVERAGE)
    end = cov.set_index("oid", verify_integrity=True).through_mjd
    insist(set(end.index) == set(m.oid) and end.le(t).all() and end.ge(vis.groupby("oid").mjd.max()).all() and
           not cov.source_receipt.map(norm).isin(reconcile.BAD).any(), "Incomplete coverage receipt")
    history = batches(f / "tracking")
    keys = ["oid", "pid", "band"]
    current = vis.set_index(keys)
    for old in history:
        prev = read(old / "coverage.csv", COVERAGE).set_index("oid").through_mjd
        past = read(old / "visits.csv", legacy.VISIT).set_index(keys)
        insist(end.reindex(prev.index).ge(prev).all() and past.index.isin(current.index).all(), "Follow-up retracted")
        insist(np.array_equal(current.loc[past.index].values, past.values), "Tracked measurement changed")
    d = profile(m, vis, end, t)
    complete = d.followup.eq("complete")
    ledger = legacy.registry(m, vis, complete)
    if source is None:
        dest = append(f / "tracking", history, t)
    else:
        insist(t >= hi + HORIZON + LAG and complete.all(), "Incomplete or censored follow-up")
        frame = census(source, m)
        if group == "development":
            dest = f / "predictions"
            dest.mkdir()
            csv(dest / "census.csv", frame)
            dump(dest / "metadata.json", dict(status="metadata_only", sources=provenance(group)))
        else:
            return m, vis, cov, curves, d, ledger, frame
    save_followup(dest, vis, cov, d, ledger)
    legacy.seal(dest)


def save_followup(dest, vis, cov, d, ledger):
    for name, data in [("visits", vis), ("coverage", cov), ("profile", d), ("ledger", ledger)]:
        csv(dest / (name + ".csv"), data)
    dump(dest / "followup.json", {k: int(d.followup.eq(k).sum()) for k in ["pending", "overdue", "complete"]})
