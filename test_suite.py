"""
RELEASE HEADER
Purpose : Controlled verifier tests: 20 hand-built (evidence, text, expected
          verdict) cases, each targeting one verification path or a past bug.
Inputs  : none (fixture defined in the file)
Outputs : printed PASS/FAIL per case; expected "20/20 test cases passed as expected"
Run     : python test_suite.py
Paper   : Verifier evaluation, part A (controlled cases).
------------------------------------------------------------------------
Controlled test suite for the claim verification mechanism. Each case is a
constructed (evidence, claim-text) pair with a hand-labeled expected
outcome, targeting one specific verification path. This is the paper's
Evaluation Part A: it tests whether the VERIFIER is correct, independent
of any specific video or the LLM's ecological knowledge.

Each test case documents which real bug (found during development) it
regression-tests, where applicable.

Usage: python test_suite.py
"""
from claim_schema import (SurveyEvidence, SpeciesEvidence, DiversityEvidence,
                           verify_report, Claim, ClaimType)
from claim_parser import parse_report

EV = SurveyEvidence(
    survey_id="test",
    species=[
        SpeciesEvidence("Lutjanus campechanus", "species",
                        count_unique_tracks=7, count_max_frame=7,
                        conf_mean=0.91, conf_min=0.85, frames_present=120,
                        occupancy_frac=0.4),
        SpeciesEvidence("Chaetodon sedentarius", "species",
                        count_unique_tracks=2, count_max_frame=1,
                        conf_mean=0.59, conf_min=0.5, frames_present=22,
                        occupancy_frac=0.02),
        SpeciesEvidence("Lutjanidae", "family", backed_off_from="Rhomboplites aurorubens",
                        backoff_reason="conf_mean=0.52 < thr=0.55",
                        count_unique_tracks=3, count_max_frame=1,
                        conf_mean=0.52, conf_min=0.4, frames_present=37,
                        occupancy_frac=0.05),
    ],
    diversity=DiversityEvidence(richness=3, shannon=0.87, simpson=0.5,
                                dominance_taxon="Lutjanus campechanus",
                                dominance_frac=0.58),
    coverage_low_conf_frac=0.13, coverage_frames_dropped=0,
)

CASES = []

def case(cid, desc, text, expect_fn):
    CASES.append((cid, desc, text, expect_fn))

def all_supported(claims, results):
    fails = [r for r in results if not r.supported]
    return (len(fails) == 0, f"{len(fails)} unexpected fail(s)")

# Expectation helper: exactly n unsupported claims (optionally of one severity).
def exactly_n_fail(n, severity=None):
    def f(claims, results):
        fails = [r for r in results if not r.supported and
                  (severity is None or r.severity == severity)]
        return (len(fails) == n, f"expected {n} fail(s), got {len(fails)}")
    return f

def zero_claims(claims, results):
    return (len(claims) == 0, f"expected 0 claims, got {len(claims)}")


case("E1", "correct species-level count, should pass",
     "Seven Lutjanus campechanus were observed.",
     all_supported)

case("E2", "wrong count for a real species, should fail",
     "Twelve Lutjanus campechanus were observed.",
     exactly_n_fail(1))

case("E3", "correctly reported at family rank, should pass",
     "The family Lutjanidae was recorded with three unique tracks.",
     all_supported)

case("E4", "asserts species rank on backed-off evidence, should fail "
     "(regression: core backoff-enforcement behavior)",
     "Three Rhomboplites aurorubens were observed.",
     exactly_n_fail(1))

case("E5", "two taxa with two different counts in ONE sentence -- "
     "regression test for a real parser bug where the second taxon's "
     "count was misattributed to the first",
     "Lutjanus campechanus was observed with 7 individuals, and "
     "Chaetodon sedentarius was observed with 2 individuals.",
     all_supported)

case("E6", "frames-present count, distinct quantity from individual "
     "count -- regression test for conflating the two",
     "Chaetodon sedentarius was detected in 22 frames.",
     all_supported)

case("E7", "percentage should never be read as a raw count -- "
     "regression test",
     "Lutjanus campechanus accounted for 58% of all individuals.",
     all_supported)

case("E8", "'N other species' should not be attributed as this "
     "taxon's count -- regression test",
     "In addition to Lutjanus campechanus, two other species were present.",
     all_supported)


case("A1", "correct Shannon value, should pass",
     "Shannon diversity was 0.87.",
     all_supported)

case("A2", "wrong Shannon value, should fail",
     "Shannon diversity was 2.50.",
     exactly_n_fail(1))

case("A3", "richness given as a spelled-out number word -- regression "
     "test for word-number parsing",
     "Species richness was recorded as three.",
     all_supported)

case("A4", "coverage percentage, a stat type added after a real gap "
     "was found (originally unchecked, silently 'passed')",
     "13% of detections were classified as low-confidence.",
     all_supported)


case("I1", "cites supported evidence, correctly hedged given backed-off "
     "source, should pass",
     "The family Lutjanidae was recorded with three unique tracks. This "
     "suggests the presence of an unidentified lutjanid, which may "
     "indicate additional species diversity.",
     exactly_n_fail(0))

case("I2", "interpretation resting on backed-off evidence with NO hedge "
     "language, should fail",
     "The family Lutjanidae was recorded with three unique tracks. This "
     "confirms additional species diversity in the habitat.",
     exactly_n_fail(1))

case("I3", "asserts a WRONG family name (adjectival form) for a backed-off "
     "detection -- regression test for a real observed model error",
     "The family Lutjanidae was recorded with three unique tracks. This "
     "suggests the presence of an unidentified serranid, which may "
     "indicate additional diversity.",
     exactly_n_fail(1))

case("I4", "asserts the CORRECT family adjectival form, should pass",
     "The family Lutjanidae was recorded with three unique tracks. This "
     "suggests the presence of an unidentified lutjanid.",
     all_supported)

case("I5", "citation resolves to a NON-adjacent prior claim, not the "
     "nearest one -- regression test for naive nearest-preceding linking",
     "Lutjanus campechanus was the dominant taxon with 7 tracked "
     "individuals. Chaetodon sedentarius was also present at low "
     "confidence. Shannon diversity was 0.87. The strong dominance of "
     "Lutjanus campechanus suggests favorable conditions for that "
     "species specifically.",
     lambda c, r: (
         any(cl.claim_type == ClaimType.INTERPRETIVE and 0 in cl.cites
             for cl in c),
         "expected the final interpretive claim to cite claim 0 "
         "(Lutjanus), not the nearest-preceding claim"))


case("P1", "sentence explaining WHY backoff occurred should produce ZERO "
     "claims, not a false extractive rank-violation -- regression test "
     "for a real early bug",
     "The detector had initially attempted to identify this as "
     "Rhomboplites aurorubens, but due to the lower confidence, it was "
     "classified at the family level instead.",
     zero_claims)

case("P2", "alternate phrasing of the same procedural pattern",
     "The system attempted to back off from Rhomboplites aurorubens but "
     "could not confirm it with sufficient confidence.",
     zero_claims)


case("T1", "template report should be 100% self-consistent by "
     "construction -- sanity check on the floor condition",
     None,
     all_supported)


def run():
    from generate_report import template_report
    passed, failed = 0, []
    for cid, desc, text, expect_fn in CASES:
        if text is None:
            # A case without text uses the deterministic template report.
            text = template_report(EV)
        claims = parse_report(text, EV)
        results = verify_report(claims, EV)
        ok, detail = expect_fn(claims, results)
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failed.append((cid, desc, detail))
        print(f"[{status}] {cid}: {desc}")
        if not ok:
            print(f"       -> {detail}")
            for i, (c, r) in enumerate(zip(claims, results)):
                tag = "ok  " if r.supported else "FAIL"
                print(f"         {tag} #{i} {c.claim_type.value}: {r.reason}")

    print(f"\n{passed}/{len(CASES)} test cases passed as expected")
    if failed:
        print("Failing cases:")
        for cid, desc, detail in failed:
            print(f"  {cid}: {desc} -- {detail}")
    return passed, len(CASES)


if __name__ == "__main__":
    run()
