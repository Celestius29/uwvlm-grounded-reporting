"""
RELEASE HEADER
Purpose : Sentence-level agreement between the LLM judge and the frozen
          verifier per model and condition: confusion matrices, Cohen's kappa,
          how many sentences each flags.
Inputs  : llm_judge_all.json, pipeline_results_seeds.json, pipeline_results_models.json
Outputs : judge_vs_verifier.txt (and the same text printed)
Run     : python judge_vs_verifier.py
Paper   : LLM-judge baseline, agreement with the verifier.
------------------------------------------------------------------------
Sentence-level agreement between the LLM judge (llm_judge_all.json) and the
frozen rule-based verifier, per generator model and condition.

Both are reduced to a sentence flag:
  judge     hard_error -> hard, soft_issue -> soft, supported/not_checkable -> none
  verifier  any failed claim from that sentence -> hard, only warnings -> soft, else none
Sentences the judge left "unparsed" are excluded (and counted).

Prints the confusion matrix (judge x verifier), Cohen's kappa (hard/soft/none
and flagged vs not) and how many sentences each system flags. Example
sentences are printed for disagreements, never from the Mistral seed-1
reports (the blind human-annotation set).

Usage:  python judge_vs_verifier.py            (writes judge_vs_verifier.txt too)
"""
import json, sys
from collections import Counter, defaultdict

from claim_parser import parse_report, split_sentences
from claim_schema import verify_report
from reverify_saved import evidence_from_json
from build_condition_table import categorize

CONDS = ["unconstrained", "structured", "verified", "full"]
FL = ["hard", "soft", "none"]
HELDOUT = ("mistral-7b-v0.3", 1)          # (model, seed) never shown as examples


# Map claim-level verdicts to sentences: any hard fail -> hard, only warnings -> soft.
def verifier_sentence_labels(report, ev):
    """(flags, reasons): per sentence of split_sentences(report), 'hard' /
    'soft' / 'none' and the list of verifier reasons."""
    sents = split_sentences(report)
    claims = parse_report(report, ev)
    results = verify_report(claims, ev)
    flags, why = ["none"] * len(sents), [[] for _ in sents]
    ptr = 0
    for c, x in zip(claims, results):
        while ptr < len(sents) and sents[ptr] != c.text:
            ptr += 1
        if ptr == len(sents):
            raise RuntimeError("claim sentence not found in the split: " + c.text[:60])
        if not x.supported:
            why[ptr].append(f"{x.severity}: {categorize(x.reason)}")
            flags[ptr] = "hard" if (x.severity == "fail" or flags[ptr] == "hard") else "soft"
    return sents, flags, why


# Judge label -> hard / soft / none, the same scale as the verifier.
def judge_flag(label):
    return {"hard_error": "hard", "soft_issue": "soft",
            "supported": "none", "not_checkable": "none"}.get(label)


def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan"), float("nan")
    po = sum(a == b for a, b in pairs) / n
    c1, c2 = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(c1[k] * c2[k] for k in set(c1) | set(c2)) / (n * n)
    return po, ((po - pe) / (1 - pe) if pe < 1 else float("nan"))


def load_runs():
    runs = {}
    for r in json.load(open("pipeline_results_seeds.json")):
        if r["condition"] != "template":
            runs[("qwen3-8b", r["video"], r["condition"], r["seed"])] = r
    for r in json.load(open("pipeline_results_models.json")):
        runs[(r["model"], r["video"], r["condition"], r["seed"])] = r
    return runs


def main():
    out_lines = []

    def say(s=""):
        print(s)
        out_lines.append(s)

    judged = json.load(open("llm_judge_all.json"))
    runs = load_runs()
    rows = []          # (model, cond, video, seed, idx, sentence, judge_label, jflag, vflag, why)
    unparsed = Counter()
    missing = 0
    for e in judged:
        k = (e["model"], e["video"], e["condition"], e["seed"])
        r = runs.get(k)
        if r is None:
            missing += 1
            continue
        sents, vflags, why = verifier_sentence_labels(r["report"], evidence_from_json(r["evidence"]))
        if len(sents) != len(e["labels"]):
            sys.exit(f"sentence count mismatch for {k}")
        for i, (s, lab, vf, w) in enumerate(zip(sents, e["labels"], vflags, why)):
            jf = judge_flag(lab["label"])
            if jf is None:
                unparsed[e["model"]] += 1
                continue
            rows.append((e["model"], e["condition"], e["video"], e["seed"], i + 1, s,
                         lab["label"] + (f" ({lab['error_type']})" if lab["error_type"] else ""),
                         jf, vf, w))

    models = list(dict.fromkeys(r[0] for r in rows))
    n_reports = Counter(e["model"] for e in judged)
    say("LLM JUDGE (Qwen3-8B, greedy) vs FROZEN VERIFIER: sentence-level agreement")
    say(f"judge file llm_judge_all.json: {len(judged)} reports"
        + (f" ({missing} without a saved run, skipped)" if missing else ""))
    say("flags: hard = hard_error / failed claim, soft = soft_issue / warning only, none = rest")
    say("")

    def block(sub, title):
        cm = Counter((r[7], r[8]) for r in sub)
        say(title)
        say(f"  {'judge / verifier':18s}" + "".join(f"{v:>8s}" for v in FL) + f"{'total':>8s}")
        for j in FL:
            say(f"  {j:18s}" + "".join(f"{cm[(j, v)]:8d}" for v in FL)
                + f"{sum(cm[(j, v)] for v in FL):8d}")
        po3, k3 = kappa([(r[7], r[8]) for r in sub])
        po2, k2 = kappa([(r[7] != "none", r[8] != "none") for r in sub])
        poh, kh = kappa([(r[7] == "hard", r[8] == "hard") for r in sub])
        say(f"  agreement hard/soft/none {po3:.3f} kappa {k3:.3f} | flagged vs not {po2:.3f} "
            f"kappa {k2:.3f} | hard vs not {poh:.3f} kappa {kh:.3f}")
        say("")

    for m in models:
        sub = [r for r in rows if r[0] == m]
        say("=" * 96)
        say(f"{m}: {n_reports[m]} reports, {len(sub)} sentences"
            + (f", {unparsed[m]} unparsed by the judge (excluded)" if unparsed[m] else ""))
        say("=" * 96)
        block(sub, "all conditions")
        say(f"  {'condition':14s}{'sent':>6s}{'judge flags':>13s}{'verif flags':>13s}{'both':>7s}"
            f"{'judge hard':>12s}{'verif hard':>12s}{'kappa(flag)':>13s}{'kappa(hard)':>13s}")
        for c in CONDS:
            s2 = [r for r in sub if r[1] == c]
            if not s2:
                continue
            jf = sum(r[7] != "none" for r in s2)
            vf = sum(r[8] != "none" for r in s2)
            both = sum(r[7] != "none" and r[8] != "none" for r in s2)
            _, k2 = kappa([(r[7] != "none", r[8] != "none") for r in s2])
            _, kh = kappa([(r[7] == "hard", r[8] == "hard") for r in s2])
            say(f"  {c:14s}{len(s2):6d}{jf:13d}{vf:13d}{both:7d}"
                f"{sum(r[7] == 'hard' for r in s2):12d}{sum(r[8] == 'hard' for r in s2):12d}"
                f"{k2:13.3f}{kh:13.3f}")
        say("")

    say("=" * 96)
    say("ALL MODELS")
    block(rows, "all models, all conditions")

    say("=" * 96)
    say("EXAMPLE DISAGREEMENTS (up to 4 per model and direction; Mistral seed-1 reports excluded)")
    for m in models:
        cand = [r for r in rows if r[0] == m and (r[0], r[3]) != HELDOUT]
        for title, pick in [("judge says hard_error, verifier flags nothing",
                             lambda r: r[7] == "hard" and r[8] == "none"),
                            ("verifier fails a claim, judge says supported/not_checkable",
                             lambda r: r[8] == "hard" and r[7] == "none")]:
            ex = [r for r in cand if pick(r)]
            say(f"\n{m}: {title} ({len(ex)} sentences)")
            for r in ex[:4]:
                say(f"  [{r[2]} {r[1]} seed {r[3]} #{r[4]}] judge: {r[6]}; verifier: "
                    f"{', '.join(r[9]) or 'none'}")
                say(f"     {r[5][:220]}")

    open("judge_vs_verifier.txt", "w", encoding="utf-8").write("\n".join(out_lines) + "\n")
    print("\nwrote judge_vs_verifier.txt")


if __name__ == "__main__":
    main()
