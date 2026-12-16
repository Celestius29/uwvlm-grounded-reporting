"""
RELEASE HEADER
Purpose : Qwen3-8B runs: every clip x condition (template + 4 LLM conditions)
          at seeds 42, 1, 2, 3, 4, each report parsed and verified. Resumable.
Inputs  : videos, detector weights, qwen3-8b/
Outputs : pipeline_results_seeds.json
Run     : python run_seeds.py pilot_clip.mp4 clip3_fwc.mp4 --seeds 42 1 2 3 4
Paper   : Condition table (mean +- SD over seeds); source of all Qwen numbers.
------------------------------------------------------------------------
Run every clip and condition at several generation seeds, with the
corrected evidence records. Resumable; writes pipeline_results_seeds.json
and does not touch pipeline_results.json.

Usage:
    python run_seeds.py pilot_clip.mp4 clip3_fwc.mp4
    python run_seeds.py pilot_clip.mp4 clip3_fwc.mp4 --seeds 42 1 2 3 4
"""
import argparse, json

from evidence_bridge import run_survey
from generate_report import Generator, template_report, SYSTEM_PROMPTS
from claim_parser import parse_report
from claim_schema import verify_report, summarize

OUT = "pipeline_results_seeds.json"
CONDITIONS = ["template"] + list(SYSTEM_PROMPTS)


def evidence_to_json(ev):
    return {"survey_id": ev.survey_id,
            "species": [vars(s) for s in ev.species],
            "diversity": vars(ev.diversity),
            "coverage_low_conf_frac": ev.coverage_low_conf_frac,
            "coverage_frames_dropped": ev.coverage_frames_dropped}


# Generate one report, parse it into claims, verify, and keep fails + evidence.
def run_one(video, condition, seed, ev, gen):
    report = template_report(ev) if condition == "template" else gen.generate(condition, ev, seed=seed)
    claims = parse_report(report, ev)
    results = verify_report(claims, ev)
    fails = [{"claim_index": r.claim_index, "claim_type": r.claim_type.value,
              "severity": r.severity, "reason": r.reason}
             for r in results if not r.supported]
    return {"video": video, "condition": condition, "seed": seed, "report": report,
            "n_claims": len(claims), "summary": summarize(results), "fails": fails,
            "evidence": evidence_to_json(ev)}


def main(videos, seeds, weights, conf_thr):
    try:
        out = json.load(open(OUT))
    except FileNotFoundError:
        out = []
    done = {(r["video"], r["condition"], r["seed"]) for r in out}
    print(f"resuming -- {len(done)} runs already done")
    gen = Generator()
    for video in videos:
        print(f"\nrunning detector+tracker on {video}...")
        ev = run_survey(video, weights, conf_thr)
        for seed in seeds:
            for cond in CONDITIONS:
                # The template condition has no randomness: run it once.
                if cond == "template" and seed != seeds[0]:
                    continue          # deterministic: one run is enough
                if (video, cond, seed) in done:
                    continue
                r = run_one(video, cond, seed, ev, gen)
                out.append(r)
                json.dump(out, open(OUT, "w"), indent=2)
                print(f"  seed {seed:>3} {cond:14s} {r['n_claims']:3d} claims, {len(r['fails']):2d} unsupported")
    print(f"\nall runs in {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("videos", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2, 3, 4])
    p.add_argument("--weights", default="runs/detect/runs_ablation/yolo26s/weights/best.pt")
    p.add_argument("--conf-thr", type=float, default=0.55)
    a = p.parse_args()
    main(a.videos, a.seeds, a.weights, a.conf_thr)
