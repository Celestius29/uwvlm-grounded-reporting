"""
RELEASE HEADER
Purpose : Re-check saved reports with the current (frozen) verifier against
          the evidence stored with each run; no detector, no model. Its
          evidence_from_json() is used by most analysis scripts.
Inputs  : a results JSON (pipeline_results*.json)
Outputs : the same file updated in place (backup *_before_reverify.json written first)
Run     : python reverify_saved.py pipeline_results_seeds.json
Paper   : Applies verifier v2 to all saved runs.
------------------------------------------------------------------------
Re-check saved runs with the current parser and verifier, against the
evidence record stored with each run (no detector, no language model).
Updates the file in place; a backup is written first.

Usage:
    python reverify_saved.py pipeline_results.json
    python reverify_saved.py pipeline_results_seeds.json
"""
import json, shutil, sys
from claim_schema import (SurveyEvidence, SpeciesEvidence, DiversityEvidence,
                          verify_report, summarize)
from claim_parser import parse_report


# Rebuild the SurveyEvidence dataclasses from the JSON stored with a run.
def evidence_from_json(e):
    return SurveyEvidence(
        survey_id=e["survey_id"],
        species=[SpeciesEvidence(**s) for s in e["species"]],
        diversity=DiversityEvidence(**e["diversity"]),
        coverage_low_conf_frac=e["coverage_low_conf_frac"],
        coverage_frames_dropped=e["coverage_frames_dropped"])


def main():
    path = sys.argv[1]
    runs = json.load(open(path))
    shutil.copy(path, path.replace(".json", "_before_reverify.json"))
    changed = 0
    for r in runs:
        ev = evidence_from_json(r["evidence"])
        claims = parse_report(r["report"], ev)
        results = verify_report(claims, ev)
        fails = [{"claim_index": x.claim_index, "claim_type": x.claim_type.value,
                  "severity": x.severity, "reason": x.reason} for x in results if not x.supported]
        if fails != r["fails"] or len(claims) != r["n_claims"]:
            changed += 1
            tag = f" seed {r['seed']}" if "seed" in r else ""
            print(f"  {r['video']} / {r['condition']}{tag}: unsupported {len(r['fails'])} -> {len(fails)}, "
                  f"claims {r['n_claims']} -> {len(claims)}")
        r["n_claims"], r["summary"], r["fails"] = len(claims), summarize(results), fails
    json.dump(runs, open(path, "w"), indent=2)
    print(f"re-verified {len(runs)} runs, {changed} changed; backup: {path.replace('.json', '_before_reverify.json')}")


if __name__ == "__main__":
    main()
