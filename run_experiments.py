"""
RELEASE HEADER
Purpose : Experiments 1-2 generation: 3 models x 4 conditions x 2 clips x 5
          seeds = 120 reports per setting, with a richness label (species /
          taxon) and an evidence record for a given theta, read from file (no
          detector). Same prompts/decoding/templates as run_models.py. Stores
          per-claim verdicts; checks the verifier freeze; resumable.
Inputs  : backup/pipeline_results_models.json (stored theta 0.55 evidence) or
          evidence_tXXX.json (from detection_cache.py); model weights
Outputs : results_taxonlabel_tXXX.json
Run     : python -u run_experiments.py --richness-label taxon --theta 0.55 --out results_taxonlabel_t055.json
          python -u run_experiments.py --richness-label taxon --theta 0.50 --evidence evidence_t050.json --out results_taxonlabel_t050.json
Paper   : Richness-label experiment and backoff-threshold experiment.
------------------------------------------------------------------------
Generation runner for the richness-label / backoff-threshold experiments.

Same prompts, decoding (temperature 0.6, top-p 0.95, top-k 20, 600 new
tokens), seeds and chat-template handling as run_models.py, via
generate_report.Generator (Mistral: system prompt merged into the user turn;
Llama: stops on <|eot_id|>; Qwen: enable_thinking=False). Differences from
run_models.py:
  * the detector is NOT run. The evidence record comes from a file:
      theta 0.55 -> the stored record (identical in all 120 existing runs per
                    clip), read from backup/pipeline_results_models.json
      other theta -> --evidence evidence_tXX.json  ({video: evidence record})
  * --richness-label species|taxon is passed to the prompt;
  * every entry also stores "richness_label", "theta", "model_path",
    per-claim verdicts ("claims") and "verifier";
  * output goes to --out; existing result files are never written.

Resumable: entries already in --out (same model, video, condition, seed) are
skipped; the file is rewritten (atomically) after every report.

Usage:
  python -u run_experiments.py --richness-label taxon --theta 0.55 --out results_taxonlabel_t055.json
  python -u run_experiments.py ... --models qwen3-8b --videos pilot_clip.mp4 --seeds 42 \
         --conditions full --smoke          # prints evidence block and report
"""
import argparse, hashlib, json, os, re, sys, time
from datetime import datetime

FREEZE = "verifier_freeze.txt"
MODELS = {"qwen3-8b": "qwen3-8b",
          "mistral-7b-v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
          "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct"}
VIDEOS = ["pilot_clip.mp4", "clip3_fwc.mp4"]
SEEDS = [42, 1, 2, 3, 4]
CONDITIONS = ["unconstrained", "structured", "verified", "full"]
STORED = "backup/pipeline_results_models.json"


def check_freeze():
    for line in open(FREEZE, encoding="utf-8"):
        m = re.match(r"^([0-9a-f]{64})\s+(\S+)", line)
        if m and hashlib.sha256(open(m[2], "rb").read()).hexdigest() != m[1]:
            sys.exit(f"STOP: {m[2]} differs from {FREEZE}")


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def load_evidence(theta, path):
    if path:
        recs = json.load(open(path))
    elif abs(theta - 0.55) < 1e-9:
        recs = {}
        for r in json.load(open(STORED)):
            recs.setdefault(r["video"], r["evidence"])
    else:
        sys.exit(f"STOP: theta {theta} needs --evidence (no stored record for it)")
    return recs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--richness-label", choices=["species", "taxon"], required=True)
    p.add_argument("--theta", type=float, required=True)
    p.add_argument("--evidence", default=None, help="JSON {video: evidence record} for theta != 0.55")
    p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--videos", nargs="+", default=VIDEOS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    p.add_argument("--smoke", action="store_true", help="print the evidence block and each report")
    a = p.parse_args()

    check_freeze()
    from claim_parser import parse_report
    from claim_schema import verify_report, summarize
    from reverify_saved import evidence_from_json
    from generate_report import Generator, evidence_to_text

    recs = load_evidence(a.theta, a.evidence)
    evs = {v: evidence_from_json(recs[v]) for v in a.videos}

    out = json.load(open(a.out)) if os.path.exists(a.out) else []
    done = {(r["model"], r["video"], r["condition"], r["seed"]) for r in out}
    todo = [(m, v, s, c) for m in a.models for v in a.videos for s in a.seeds for c in a.conditions
            if (m, v, c, s) not in done]
    log(f"{a.out}: {len(out)} entries already saved, {len(todo)} to generate "
        f"(richness_label={a.richness_label}, theta={a.theta})")
    for v in a.videos:
        line = [l for l in evidence_to_text(evs[v], a.richness_label).splitlines() if "richness" in l]
        log(f"  {v}: {line[0].strip()}")
    if not todo:
        log("nothing to do")
        return

    t0, n_done = time.time(), 0
    for m in a.models:
        mine = [t for t in todo if t[0] == m]
        if not mine:
            continue
        import torch
        log(f"loading {m} ({MODELS[m]})")
        gen = Generator(model_path=MODELS[m])
        for _, v, s, c in mine:
            ev = evs[v]
            t1 = time.time()
            report = gen.generate(c, ev, seed=s, richness_label=a.richness_label)
            claims = parse_report(report, ev)
            res = verify_report(claims, ev)
            fails = [{"claim_index": x.claim_index, "claim_type": x.claim_type.value,
                      "severity": x.severity, "reason": x.reason} for x in res if not x.supported]
            per_claim = [{"claim_index": x.claim_index, "text": claims[x.claim_index].text,
                          "claim_type": x.claim_type.value, "supported": x.supported,
                          "severity": x.severity, "reason": x.reason} for x in res]
            out.append({"model": m, "video": v, "condition": c, "seed": s,
                        "report": report, "n_claims": len(claims),
                        "summary": summarize(res), "fails": fails,
                        "evidence": recs[v],
                        "richness_label": a.richness_label, "theta": a.theta,
                        "model_path": MODELS[m], "claims": per_claim,
                        "verifier": "v2, frozen 2026-12-03 (verifier_freeze.txt)"})
            # Atomic save after every report (write a temp file, then rename).
            tmp = a.out + ".tmp"
            json.dump(out, open(tmp, "w"), indent=2)
            os.replace(tmp, a.out)
            n_done += 1
            eta = (time.time() - t0) / n_done * (len(todo) - n_done) / 60
            log(f"{n_done:3d}/{len(todo)} {m:16s} {v:15s} seed {s:>2} {c:14s} "
                f"{len(claims):3d} claims {len(fails):2d} unsupported  {time.time() - t1:5.1f}s  "
                f"ETA {eta:5.0f} min" + ("   !! EMPTY REPORT" if not report.strip() else ""))
            if a.smoke:
                print("\n----- evidence block in the prompt -----")
                print(evidence_to_text(ev, a.richness_label))
                print("\n----- report -----")
                print(report)
                print("-----", flush=True)
        del gen
        torch.cuda.empty_cache()
    check_freeze()
    log(f"done: {len(out)} entries in {a.out}")


if __name__ == "__main__":
    main()
