"""
RELEASE HEADER
Purpose : Map each verifier failure reason to an error category and print the
          per-condition table for the seed-42 runs. categorize() is imported by
          most analysis scripts.
Inputs  : pipeline_results.json
Outputs : printed table
Run     : python build_condition_table.py
Paper   : Condition table (Table 3), error categories.
------------------------------------------------------------------------
Per-condition error-type breakdown (the paper's condition table). Reads
pipeline_results.json directly and categorizes each failure by its actual
verifier reason string (pattern match against claim_schema.py's reasons).

Usage: python build_condition_table.py
"""
import json
from collections import defaultdict

CONDITIONS = ["template", "unconstrained", "structured", "verified", "full"]

# (category, substring 1, substring 2) matched against claim_schema.py's reason strings.
CATEGORIES = [
    ("rank_violation", "asserts rank=", "but detector only resolved to rank="),
    ("wrong_family", "asserts family", "wrong family name"),
    ("count_error", "count ", "matches neither"),
    ("count_error", "count ", "does not match"),
    ("frame_count_error", "asserts", "frames present, evidence shows"),
    ("confidence_error", "asserts confidence", None),
    ("stat_error", "recomputed", "claim asserts"),
    ("unlisted_species", "not present in evidence at all", None),
    ("common_name", "common name", "reference list"),
    ("missing_hedge", "rests on a backed-off", "no hedging language"),
    ("missing_citation", "cites no supporting evidence", None),
    ("unresolved_citation", "cited claim indices don't resolve", None),
    ("unknown_stat", "unknown stat", None),
]


def categorize(reason):
    for cat, needle1, needle2 in CATEGORIES:
        if needle1 in reason and (needle2 is None or needle2 in reason):
            return cat
    return "other"


def main():
    data = json.load(open("pipeline_results.json"))

    table = {c: defaultdict(int) for c in CONDITIONS}
    totals = {c: {"claims": 0, "unsupported": 0} for c in CONDITIONS}

    for row in data:
        cond = row["condition"]
        if cond not in table:
            continue
        totals[cond]["claims"] += row["n_claims"]
        totals[cond]["unsupported"] += len(row["fails"])
        for f in row["fails"]:
            table[cond][categorize(f["reason"])] += 1

    all_cats = sorted({cat for c in table.values() for cat in c})

    print(f"{'Condition':15s} {'Claims':>7s} {'Unsupported':>12s} " +
          " ".join(f"{c[:14]:>14s}" for c in all_cats))
    for cond in CONDITIONS:
        row_counts = " ".join(f"{table[cond].get(c, 0):>14d}" for c in all_cats)
        print(f"{cond:15s} {totals[cond]['claims']:7d} "
              f"{totals[cond]['unsupported']:12d} {row_counts}")
    if "other" in all_cats:
        print("\n!! some failures fell into 'other' -- paste their reasons so the "
              "categories can be extended")

    print("\nLaTeX table body (edit column headers/order to taste):")
    print(r"\begin{tabular}{l" + "r" * (3 + len(all_cats)) + "}")
    print(r"\toprule")
    print("Condition & Claims & Unsupp. & Rate & " + " & ".join(
        c.replace("_", " ").title() for c in all_cats) + r" \\")
    print(r"\midrule")
    for cond in CONDITIONS:
        n, u = totals[cond]["claims"], totals[cond]["unsupported"]
        rate = f"{100 * u / n:.1f}\\%" if n else "--"
        vals = " & ".join(str(table[cond].get(c, 0)) for c in all_cats)
        print(f"{cond.capitalize()} & {n} & {u} & {rate} & {vals} " + r"\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    main()