"""Verify the archived counts and derived ratios offline with the standard library."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, description):
    if not condition:
        raise ValueError(description)


def verify(table, expected, n, ibc, budget):
    check(len(table) == len(expected), "Unexpected number of arms")
    for row in table:
        arm = row["arm"]
        tp = int(row["tp"])
        check((tp, int(row["n"]), int(row["ibc"]), int(row["reviews"])) ==
              (expected.pop(arm), n, ibc, budget), arm)
        check(int(row["fp"]) + tp == budget, arm + " accounting")
        metrics = dict(precision=tp/budget, recall=tp/ibc, enrichment=(tp/budget)/(ibc/n))
        for field, value in metrics.items():
            check(math.isclose(float(row[field]), value, rel_tol=1e-10), arm + " " + field)
        print(f"{arm:12} {tp}/{budget}   precision {tp/budget:.1%}   "
              f"recall {tp/ibc:.1%}   enrichment {metrics['enrichment']:.2f}x")


def main():
    print("Chronological confirmation")
    path = "host_dev/confirmation/results/"
    confirm = [r for r in rows(path + "queues.csv")
               if r["scope"] == "pooled" and r["k"] == "25"
               and r["arm"] in ("P0", "published", "nested")]
    verify(confirm, {"P0": 29, "published": 29, "nested": 25}, 2029, 109, 62)
    tests = json.loads((ROOT / path / "testing.json").read_text(encoding="utf-8"))
    check(tests["a"]["passed"] and not tests["b"]["passed"], "Confirmatory decisions")
    check([tests["b"][key] for key in ("delta", "lower", "upper")] == [4, -4, 12],
          "Paired difference")
    print("G7 withheld identities")
    g7 = [r for r in rows("g7_round/release/outcomes/summary.csv") if r["scope"] == "pooled"]
    verify(g7, {"C2": 20, "P0prime": 21, "published": 14}, 956, 37, 29)
    subtypes = rows("results/recovery.csv")
    for labels in ({"Ib", "Ic", "Ic-BL", "Ib/c"}, {"One filter", "Two filters"},
                   {"1–13", "14 or more"}):
        subset = [r for r in subtypes if r["chronological_sample"] in labels]
        check(len(subset) == len(labels), "Missing subgroup")
        check(sum(int(r["eligible_Ibc"]) for r in subset) == 109, "Subgroup denominator")
        check(sum(int(r["selected_PR"]) for r in subset) == 29, "Subgroup yield")
    print("All aggregate checks passed.")


if __name__ == "__main__":
    main()
