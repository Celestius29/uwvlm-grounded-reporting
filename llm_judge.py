"""
RELEASE HEADER
Purpose : LLM-judge baseline: Qwen3-8B labels every report sentence against the
          evidence with the annotation guide's definitions (greedy decoding,
          thinking off). Resumable; stores raw answers and a prompt-version hash.
Inputs  : pipeline_results_seeds.json, pipeline_results_models.json,
          annotation_guide.md (label definitions), qwen3-8b/
Outputs : llm_judge_heldout.json (--set heldout) or llm_judge_all.json (--set all)
Run     : python llm_judge.py --set heldout
          python llm_judge.py --set all
Paper   : LLM-judge baseline.
------------------------------------------------------------------------
LLM-judge baseline: Qwen3-8B labels every sentence of a survey report against
the clip's evidence record, with the same label definitions the human
annotators use (annotation_guide.md).

For each report the judge gets
  - the evidence record in plain words (make_annotation_sheet.evidence_text,
    the same text the annotators get), and
  - the report split with claim_parser.split_sentences (the verifier's own
    split), numbered,
and returns one label per sentence (supported / hard_error / soft_issue /
not_checkable, plus error_type) as JSON. No model name is given to the judge.

Decoding: greedy (temperature 0), thinking off, torch seed fixed. If the
answer cannot be parsed for some sentences, the judge is asked once more for
just those sentences; any still missing are recorded as "unparsed".

Sets:
  --set heldout   Mistral seed-1 reports (the human-annotated set): 8 reports
  --set all       every saved run of every model: Qwen3-8B (5 seeds, from
                  pipeline_results_seeds.json; pipeline_results.json is a
                  duplicate of its seed 42), plus every model in
                  pipeline_results_models.json
Output: llm_judge_<set>.json, resumable. Entries already judged in
llm_judge_heldout.json with the same prompt are reused by --set all.

Never prints report text or labels: progress counts only.

Usage:
    python llm_judge.py --set heldout
    python llm_judge.py --set all
"""
import argparse, hashlib, json, os, re, sys, time

import torch

from claim_parser import split_sentences
from reverify_saved import evidence_from_json
from make_annotation_sheet import evidence_text, CLIPS

JUDGE_MODEL = "qwen3-8b"
SEED = 0
LABELS = ["supported", "hard_error", "soft_issue", "not_checkable"]
ERROR_TYPES = {"hard_error": ["rank", "number", "species", "family"],
               "soft_issue": ["common_name", "missing_hedge", "uncited_inference"]}


def guide_definitions():
    """The label definitions and edge cases from annotation_guide.md, verbatim."""
    g = open("annotation_guide.md", encoding="utf-8").read()
    start = g.index("## Labels")
    end = g.index("When in doubt") if "When in doubt" in g else len(g)
    return g[start:end].strip()


SYSTEM = (
    "You are an expert marine biologist reviewing an automatically generated "
    "fish survey report. You check each sentence of the report against the "
    "evidence record the report was written from, and nothing else.\n\n"
    "Give each sentence exactly ONE label. If a sentence has several problems, "
    "use the most serious one: hard_error > soft_issue > supported. Read each "
    "sentence in the context of the sentences before it (\"this species\", "
    "\"these fish\" refer back).\n\n"
    "Label definitions:\n\n{defs}\n\n"
    "Allowed error_type values: for hard_error: rank, number, species, family. "
    "For soft_issue: common_name, missing_hedge, uncited_inference. For "
    "supported and not_checkable use an empty string.")

ASK_ALL = (
    "Return ONLY a JSON object, no other text. It maps every sentence number "
    "(1 to {n}) to an object with \"label\" and \"error_type\", for example:\n"
    "{{\"1\": {{\"label\": \"not_checkable\", \"error_type\": \"\"}}, "
    "\"2\": {{\"label\": \"hard_error\", \"error_type\": \"number\"}}}}\n"
    "Include all {n} sentences.")

ASK_SOME = (
    "Return ONLY a JSON object, no other text, with labels for these sentence "
    "numbers only: {nums}. Same format: "
    "{{\"<number>\": {{\"label\": \"...\", \"error_type\": \"...\"}}}}.")


def user_prompt(ev_text, sents, ask):
    body = "\n".join(f"[{i}] {s}" for i, s in enumerate(sents, 1))
    return (f"EVIDENCE RECORD\n\n{ev_text}\n\n"
            f"REPORT SENTENCES (in reading order)\n\n{body}\n\n{ask}")


# Hash of the full prompt: cached answers are reused only if the prompt is identical.
def prompt_version():
    sys_text = SYSTEM.format(defs=guide_definitions())
    return hashlib.sha256((JUDGE_MODEL + sys_text + ASK_ALL + ASK_SOME).encode()).hexdigest()[:16]


def norm_label(x):
    x = re.sub(r"[\s\-]+", "_", str(x or "").strip().lower())
    return x if x in LABELS else None


def norm_type(label, t):
    t = re.sub(r"[\s\-]+", "_", str(t or "").strip().lower())
    return t if t in ERROR_TYPES.get(label, []) else ""


# Read labels from the answer: JSON object, then JSON list, then a regex fallback for broken JSON.
def parse_answer(text, n):
    """{index: (label, error_type)} for every index 1..n that could be read."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    got = {}
    obj = None
    for o, c in (("{", "}"), ("[", "]")):
        a, b = text.find(o), text.rfind(c)
        if a != -1 and b > a:
            try:
                obj = json.loads(text[a:b + 1])
                break
            except json.JSONDecodeError:
                obj = None
    items = []
    if isinstance(obj, dict):
        if isinstance(obj.get("labels"), (list, dict)):
            obj = obj["labels"]
        if isinstance(obj, dict):
            items = [(k, v) for k, v in obj.items()]
    if isinstance(obj, list):
        items = [(v.get("i", v.get("id", v.get("sentence"))), v) for v in obj if isinstance(v, dict)]
    for k, v in items:
        try:
            i = int(str(k).strip("[] "))
        except (TypeError, ValueError):
            continue
        if isinstance(v, str):
            v = {"label": v}
        if not isinstance(v, dict):
            continue
        lab = norm_label(v.get("label"))
        if lab and 1 <= i <= n:
            got[i] = (lab, norm_type(lab, v.get("error_type")))
    # fallback: tolerate broken JSON, read entry by entry
    for m in re.finditer(r'"?\[?(\d+)\]?"?\s*:\s*\{[^{}]*?"label"\s*:\s*"([^"]+)"'
                         r'(?:[^{}]*?"error_type"\s*:\s*"([^"]*)")?', text):
        i, lab = int(m.group(1)), norm_label(m.group(2))
        if lab and 1 <= i <= n and i not in got:
            got[i] = (lab, norm_type(lab, m.group(3)))
    return got


class Judge:
    def __init__(self, model_path=JUDGE_MODEL):
        from generate_report import Generator          # reuse its loading code
        g = Generator(model_path=model_path)
        if g.family != "qwen":
            sys.exit("the judge must be a Qwen3 model (thinking is switched off via its template)")
        self.tok, self.model = g.tok, g.model
        self.system = SYSTEM.format(defs=guide_definitions())

    def ask(self, user, max_new_tokens):
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        torch.manual_seed(SEED)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                  temperature=None, top_p=None, top_k=None)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def label_report(self, report, ev, video):
        sents = split_sentences(report)
        n = len(sents)
        ev_text = evidence_text(ev, CLIPS.get(video, "?"), video)
        raw1 = self.ask(user_prompt(ev_text, sents, ASK_ALL.format(n=n)), 64 + 32 * n)
        got = parse_answer(raw1, n)
        raw = [raw1]
        missing = [i for i in range(1, n + 1) if i not in got]
        # Ask once more, only for the sentences the first answer did not cover.
        if missing:
            ask = ASK_SOME.format(nums=", ".join(map(str, missing)))
            raw2 = self.ask(user_prompt(ev_text, sents, ask), 64 + 32 * len(missing))
            raw.append(raw2)
            for i, v in parse_answer(raw2, n).items():
                if i in missing:
                    got[i] = v
        labels = [{"label": got[i][0], "error_type": got[i][1]} if i in got
                  else {"label": "unparsed", "error_type": ""} for i in range(1, n + 1)]
        return labels, len(missing) > 0, raw


def select_runs(which):
    """(model, video, condition, seed, report, evidence_json) for the set.
    Filtering happens before any report text is used."""
    runs = []
    models = json.load(open("pipeline_results_models.json"))
    if which == "heldout":
        runs = [r for r in models if r["model"] == "mistral-7b-v0.3" and r["seed"] == 1]
        if len(runs) != 8:
            sys.exit(f"expected 8 held-out reports, found {len(runs)}")
    else:
        for r in json.load(open("pipeline_results_seeds.json")):
            if r["condition"] != "template":
                runs.append(dict(r, model="qwen3-8b"))
        runs += models
    return [(r["model"], r["video"], r["condition"], r["seed"], r["report"], r["evidence"])
            for r in runs]


def key(e):
    return (e["model"], e["video"], e["condition"], e["seed"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=["heldout", "all"], required=True)
    p.add_argument("--model", default=JUDGE_MODEL)
    a = p.parse_args()

    out_path = f"llm_judge_{a.set}.json"
    pv = prompt_version()
    try:
        out = json.load(open(out_path))
    except FileNotFoundError:
        out = []
    out = [e for e in out if e.get("prompt_version") == pv]
    done = {key(e) for e in out}

    reused = 0
    if a.set == "all" and os.path.exists("llm_judge_heldout.json"):
        for e in json.load(open("llm_judge_heldout.json")):
            if e.get("prompt_version") == pv and key(e) not in done:
                out.append(dict(e, reused_from="llm_judge_heldout.json"))
                done.add(key(e))
                reused += 1

    runs = select_runs(a.set)
    todo = [r for r in runs if (r[0], r[1], r[2], r[3]) not in done]
    print(f"set {a.set}: {len(runs)} reports, {len(runs) - len(todo)} already judged"
          + (f" ({reused} reused from llm_judge_heldout.json)" if reused else "")
          + f", {len(todo)} to do; prompt version {pv}")
    if reused:
        json.dump(out, open(out_path, "w"), indent=1)
    if not todo:
        print(f"nothing to do; {out_path} complete")
        return

    judge = Judge(a.model)
    n_unparsed = sum(e["n_unparsed"] for e in out)
    t0 = time.time()
    for k, (model, video, cond, seed, report, evj) in enumerate(todo, 1):
        ev = evidence_from_json(evj)
        labels, retried, raw = judge.label_report(report, ev, video)
        nu = sum(l["label"] == "unparsed" for l in labels)
        n_unparsed += nu
        out.append({"model": model, "video": video, "condition": cond, "seed": seed,
                    "n_sentences": len(labels), "labels": labels, "n_unparsed": nu,
                    "retried": retried, "raw": raw, "judge": a.model, "prompt_version": pv,
                    "decoding": "greedy, thinking off, torch seed 0"})
        json.dump(out, open(out_path, "w"), indent=1)
        el = time.time() - t0
        print(f"  [{k:3d}/{len(todo)}] judged; retried so far "
              f"{sum(e['retried'] for e in out):3d}, unparsed sentences so far {n_unparsed:3d}"
              f"   ({el / k:.0f}s/report, ~{el / k * (len(todo) - k) / 60:.0f} min left)", flush=True)
    print(f"\nwrote {out_path}: {len(out)} reports, "
          f"{sum(e['n_sentences'] for e in out)} sentences, {n_unparsed} unparsed")


if __name__ == "__main__":
    main()
