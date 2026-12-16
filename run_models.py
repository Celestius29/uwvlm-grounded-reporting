"""
RELEASE HEADER
Purpose : Same design (4 conditions x clips x seeds) with another generator
          model; prompts, decoding and seeds identical to Qwen. Resumable.
Inputs  : videos, detector weights, Hugging Face model id
Outputs : pipeline_results_models.json
Run     : python run_models.py pilot_clip.mp4 clip3_fwc.mp4 --model mistralai/Mistral-7B-Instruct-v0.3 --name mistral-7b-v0.3
          python run_models.py pilot_clip.mp4 clip3_fwc.mp4 --model meta-llama/Llama-3.1-8B-Instruct --name llama3.1-8b
Paper   : Multi-model table (Qwen3-8B, Mistral-7B, Llama-3.1-8B).
------------------------------------------------------------------------
Run the same 4 LLM conditions x 5 seeds x clips with another generator
model. The prompts, decoding settings and seeds are those of
generate_report.py; only the model weights change. The corrected evidence
bridge and the current verifier are used. Resumable.

Writes pipeline_results_models.json (one entry per model/clip/condition/seed);
does not touch pipeline_results.json or pipeline_results_seeds.json.

Usage:
    python run_models.py --model meta-llama/Llama-3.1-8B-Instruct --name llama3.1-8b pilot_clip.mp4 clip3_fwc.mp4
"""
import argparse, json

from evidence_bridge import run_survey
from generate_report import Generator, SYSTEM_PROMPTS
from claim_parser import parse_report
from claim_schema import verify_report, summarize

OUT = "pipeline_results_models.json"
CONDITIONS = list(SYSTEM_PROMPTS)          # unconstrained, structured, verified, full


def evidence_to_json(ev):
    return {"survey_id": ev.survey_id,
            "species": [vars(s) for s in ev.species],
            "diversity": vars(ev.diversity),
            "coverage_low_conf_frac": ev.coverage_low_conf_frac,
            "coverage_frames_dropped": ev.coverage_frames_dropped}


def main(videos, model, name, seeds, weights, conf_thr):
    try:
        out = json.load(open(OUT))
    except FileNotFoundError:
        out = []
    # Resume: skip (model, clip, condition, seed) entries already saved.
    done = {(r["model"], r["video"], r["condition"], r["seed"]) for r in out}
    print(f"resuming -- {sum(1 for r in out if r['model'] == name)} runs of {name} already done")
    print(f"loading {model} ...")
    gen = Generator(model_path=model)
    for video in videos:
        print(f"\nrunning detector+tracker on {video}...")
        ev = run_survey(video, weights, conf_thr)
        for seed in seeds:
            for cond in CONDITIONS:
                if (name, video, cond, seed) in done:
                    continue
                report = gen.generate(cond, ev, seed=seed)
                claims = parse_report(report, ev)
                results = verify_report(claims, ev)
                fails = [{"claim_index": x.claim_index, "claim_type": x.claim_type.value,
                          "severity": x.severity, "reason": x.reason}
                         for x in results if not x.supported]
                out.append({"model": name, "video": video, "condition": cond, "seed": seed,
                            "report": report, "n_claims": len(claims),
                            "summary": summarize(results), "fails": fails,
                            "evidence": evidence_to_json(ev)})
                # Save after every report, so an interrupted run loses at most one report.
                json.dump(out, open(OUT, "w"), indent=2)
                print(f"  seed {seed:>3} {cond:14s} {len(claims):3d} claims, {len(fails):2d} unsupported"
                      + ("   !! empty report" if not report.strip() else ""))
    print(f"\nall runs in {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("videos", nargs="+")
    p.add_argument("--model", required=True, help="Hugging Face id or local path")
    p.add_argument("--name", required=True, help="short label used in the tables, e.g. llama3.1-8b")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2, 3, 4])
    p.add_argument("--weights", default="runs/detect/runs_ablation/yolo26s/weights/best.pt")
    p.add_argument("--conf-thr", type=float, default=0.55)
    a = p.parse_args()
    main(a.videos, a.model, a.name, a.seeds, a.weights, a.conf_thr)
