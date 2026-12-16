"""
RELEASE HEADER
Purpose : Run-to-run variance check: regenerate the 'full' report N times per
          clip (no resume) and verify each.
Inputs  : videos, detector weights, qwen3-8b/
Outputs : variance_results.json
Run     : python sample_variance.py pilot_clip.mp4 clip3_fwc.mp4 --n 3
Paper   : Variance check supporting the single-seed case studies.
------------------------------------------------------------------------
Run the 'full' condition N times per clip (fresh generation each time, no
resume/skip) to measure how much the verification result varies run to
run under temperature=0.6 sampling. This is the honest check before
reporting any single number as "the" result -- see project notes on why
a single generation was mistakenly reported as a stable rate earlier.

Does NOT touch pipeline_results.json (that stays as the canonical run the
paper's Table III and case-study figures are built from). Writes to a
separate file, variance_results.json.

Usage:
    python sample_variance.py pilot_clip.mp4 clip3_fwc.mp4 --n 3
"""
import argparse, json

from evidence_bridge import run_survey
from generate_report import Generator
from claim_parser import parse_report
from claim_schema import verify_report, summarize

WEIGHTS = "runs/detect/runs_ablation/yolo26s/weights/best.pt"
CONF_THR = 0.55
OUT_FILE = "variance_results.json"


def main(videos, n_runs):
    try:
        all_results = json.load(open(OUT_FILE))
    except FileNotFoundError:
        all_results = []

    gen = Generator()

    for video in videos:
        print(f"\n{'='*60}\n{video}\n{'='*60}")
        ev = run_survey(video, WEIGHTS, CONF_THR)

        for run_i in range(n_runs):
            print(f"\n  run {run_i+1}/{n_runs} ...")
            report = gen.generate("full", ev)  # fresh sample each call,
                                                # no seed forced here on
                                                # purpose -- this script's
                                                # whole point is measuring
                                                # natural run-to-run spread
            claims = parse_report(report, ev)
            results = verify_report(claims, ev)
            summary = summarize(results)

            hard_fails = [
                {"claim_index": r.claim_index, "reason": r.reason}
                for r in results if not r.supported and r.severity != "warn"
            ]

            row = {
                "video": video, "run": run_i, "report": report,
                "n_claims": len(claims), "summary": summary,
                "hard_fails": hard_fails,
            }
            all_results.append(row)
            json.dump(all_results, open(OUT_FILE, "w"), indent=2)

            ext = summary.get("extractive", {})
            print(f"    {len(claims)} claims, "
                  f"extractive hallucination_rate="
                  f"{ext.get('hallucination_rate', 'n/a')}")

    print(f"\n{'='*60}\nVARIANCE SUMMARY\n{'='*60}")
    print(f"{'video':20s} {'run':>4s} {'claims':>7s} {'ext_halluc_rate':>16s}")
    for r in all_results:
        ext = r["summary"].get("extractive", {})
        rate = ext.get("hallucination_rate")
        rate_s = f"{rate:.2f}" if rate is not None else "n/a"
        print(f"{r['video']:20s} {r['run']:4d} {r['n_claims']:7d} {rate_s:>16s}")

    print(f"\nfull detail in {OUT_FILE}")
    print("\nUse this spread, not a single run, to decide what to report "
          "in the paper -- e.g. 'extractive hallucination rate ranged from "
          "X to Y across N samples' is honest; a single number from one "
          "run is not.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("videos", nargs="+")
    p.add_argument("--n", type=int, default=3)
    a = p.parse_args()
    main(a.videos, a.n)
