"""
RELEASE HEADER
Purpose : Expanded-test-suite results per targeted error category (count,
          frame, rank, ...), reusing its cases and fixture.
Inputs  : expanded_test_suite.py (imported)
Outputs : printed table
Run     : python category_breakdown.py
Paper   : Verifier evaluation, per-category results.
------------------------------------------------------------------------
Fine-grained category breakdown of the 99-case expanded test suite --
not just per claim type (extractive/aggregative/interpretive), but per
the specific error category each case was built to test (count, frame,
rank, etc.). Reuses the exact CASES and EV fixture from
expanded_test_suite.py; does not redefine or duplicate them, so results
are guaranteed consistent with the already-confirmed 98/99 run.

Usage: python category_breakdown.py
"""
from expanded_test_suite import CASES, EV, PROCEDURAL_CASES
from claim_parser import parse_report
from claim_schema import verify_report


def run():
    buckets = {}  # category -> [tp, fp, fn, tn]

    for c in CASES:
        claims = parse_report(c["text"], EV)
        verify = verify_report(claims, EV)
        any_flagged = any(not r.supported for r in verify)

        expect = c["expect_error"]
        got = any_flagged

        # Confusion-matrix outcome of one case: TP/FP/FN/TN.
        if expect and got:
            outcome = "TP"
        elif not expect and got:
            outcome = "FP"
        elif expect and not got:
            outcome = "FN"
        else:
            outcome = "TN"

        cat = c["category"]
        buckets.setdefault(cat, [0, 0, 0, 0])
        idx = {"TP": 0, "FP": 1, "FN": 2, "TN": 3}[outcome]
        buckets[cat][idx] += 1

    print(f"{'Category':22s} {'N':>4s} {'TP':>4s} {'FP':>4s} {'FN':>4s} "
          f"{'TN':>4s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s}")
    print("-" * 78)

    rows_for_latex = []
    for cat in sorted(buckets):
        tp, fp, fn, tn = buckets[cat]
        n = tp + fp + fn + tn
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        rec = tp / (tp + fn) if (tp + fn) else float("nan")
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) == (prec + rec) and (prec + rec) > 0 else float("nan")
        print(f"{cat:22s} {n:4d} {tp:4d} {fp:4d} {fn:4d} {tn:4d} "
              f"{prec:7.3f} {rec:7.3f} {f1:7.3f}")
        rows_for_latex.append((cat, n, tp, fp, fn, tn, prec, rec, f1))

    print("\nLaTeX table body:")
    print(r"\begin{tabular}{lrrrrrrr}")
    print(r"\toprule")
    print(r"Category & $N$ & TP & FP & FN & TN & Precision & Recall \\")
    print(r"\midrule")
    for cat, n, tp, fp, fn, tn, prec, rec, f1 in rows_for_latex:
        label = cat.replace("_", " ").replace("extractive ", "Extractive: ").capitalize()
        rec_str = f"{rec:.3f}" if rec == rec else "--"
        print(f"{label} & {n} & {tp} & {fp} & {fn} & {tn} & {prec:.3f} & {rec_str} " + r"\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    run()
