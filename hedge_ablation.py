"""
RELEASE HEADER
Purpose : Sensitivity of interpretive-claim checking to the hedge vocabulary:
          full list vs a 10-word core list, on the interpretive test cases.
Inputs  : expanded_test_suite.py, claim_parser.py (imported)
Outputs : printed comparison
Run     : python hedge_ablation.py
Paper   : Hedge-vocabulary sensitivity check.
------------------------------------------------------------------------
Sensitivity ablation: does interpretive-claim verification depend on the
exact size of the hedge-word vocabulary, or is it robust to using a much
smaller, more conservative list? Compares the full 21-entry vocabulary
(as shipped) against a 10-entry "core" subset covering the most
canonical epistemic hedge markers, re-running every interpretive case
from the expanded test suite under each.

Reuses the exact interpretive CASES and EV fixture from
expanded_test_suite.py -- does not redefine them.

Usage: python hedge_ablation.py
"""
import claim_parser as cp
from claim_schema import verify_report
from expanded_test_suite import CASES, EV

FULL_VOCAB = list(cp.HEDGE_WORDS)  # as shipped, 21 entries

# A principled subset: the most canonical, unambiguous epistemic hedge
# markers a domain expert would likely pick first, independent of the
# specific development history that produced the full list.
CORE_VOCAB = [
    "likely", "possibly", "may", "unidentified", "uncertain",
    "potentially", "though", "could be", "seems to", "tentative",
]

INTERPRETIVE_CASES = [c for c in CASES if c["category"].startswith("interpretive")]


def score(vocab):
    # Swap the parser's hedge list in memory only (the file is not changed).
    cp.HEDGE_WORDS = vocab
    tp = fp = fn = tn = 0
    per_case = {}
    for c in INTERPRETIVE_CASES:
        claims = cp.parse_report(c["text"], EV)
        verify = verify_report(claims, EV)
        flagged = any(not r.supported for r in verify)
        expect = c["expect_error"]
        if expect and flagged:
            outcome = "TP"; tp += 1
        elif not expect and flagged:
            outcome = "FP"; fp += 1
        elif expect and not flagged:
            outcome = "FN"; fn += 1
        else:
            outcome = "TN"; tn += 1
        per_case[c["id"]] = outcome
    return tp, fp, fn, tn, per_case


def main():
    print(f"Full vocabulary: {len(FULL_VOCAB)} entries")
    print(f"Core vocabulary: {len(CORE_VOCAB)} entries")
    print(f"Interpretive cases tested: {len(INTERPRETIVE_CASES)}\n")

    tp_f, fp_f, fn_f, tn_f, per_full = score(FULL_VOCAB)
    tp_c, fp_c, fn_c, tn_c, per_core = score(CORE_VOCAB)

    cp.HEDGE_WORDS = FULL_VOCAB  # restore, hygiene for any later import

    def prf(tp, fp, fn):
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        rec = tp / (tp + fn) if (tp + fn) else float("nan")
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else float("nan")
        return prec, rec, f1

    prec_f, rec_f, f1_f = prf(tp_f, fp_f, fn_f)
    prec_c, rec_c, f1_c = prf(tp_c, fp_c, fn_c)

    print(f"{'Vocabulary':12s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'TN':>4s} "
          f"{'Prec':>7s} {'Rec':>7s} {'F1':>7s}")
    print(f"{'Full (21)':12s} {tp_f:4d} {fp_f:4d} {fn_f:4d} {tn_f:4d} "
          f"{prec_f:7.3f} {rec_f:7.3f} {f1_f:7.3f}")
    print(f"{'Core (10)':12s} {tp_c:4d} {fp_c:4d} {fn_c:4d} {tn_c:4d} "
          f"{prec_c:7.3f} {rec_c:7.3f} {f1_c:7.3f}")

    flipped = [cid for cid in per_full if per_full[cid] != per_core[cid]]
    print(f"\nCases whose outcome differs between vocabularies: {len(flipped)}")
    for cid in flipped:
        print(f"  {cid}: full={per_full[cid]}  core={per_core[cid]}")

    if not flipped:
        print("\nNo case changed outcome -- verification is robust to this "
              "vocabulary reduction; the full list's additional entries "
              "were not load-bearing for any case in the suite.")


if __name__ == "__main__":
    main()
