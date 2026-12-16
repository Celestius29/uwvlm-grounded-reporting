"""
RELEASE HEADER
Purpose : Score the frozen verifier (and the LLM judge) against the human
          labels: confusion matrices, precision / recall / F1 for flagged, hard
          and soft sentences; with --csv2 inter-annotator Cohen's kappa.
Inputs  : annotation_sheet.csv (filled), pipeline_results_models.json,
          llm_judge_heldout.json (optional), verifier_freeze.txt
Outputs : printed scores (redirect to score_annotation.txt)
Run     : python score_annotation.py --judge llm_judge_heldout.json [--csv2 annotation_sheet_2.csv]
Paper   : Human evaluation results (verifier and judge vs human).
------------------------------------------------------------------------
Score the frozen verifier (and optionally the LLM judge) against the filled
annotation sheet.

1. Checks the SHA-256 of claim_parser.py and claim_schema.py against
   verifier_freeze.txt and stops if either differs.
2. Reads annotation_sheet.csv (as saved by Excel or any editor: comma or
   semicolon, UTF-8 or Windows-1252) and checks every row is labelled and
   that the sentences still match the reports.
3. Runs the verifier on the same reports and gives each sentence a verifier
   label: hard (any hard failure on a claim from that sentence), soft (only
   warnings) or none.
4. Prints the sentence-level confusion matrix (human x system), precision
   and recall for "flagged" (human hard_error/soft_issue vs. system
   hard/soft) and for hard errors, and every disagreement with its sentence.

Options
  --judge llm_judge_heldout.json   also score the LLM judge (llm_judge.py) on the
                                   same sentences, and compare the two systems
  --csv2 annotation_sheet_2.csv    second annotator: Cohen's kappa between the two
                                   sheets; both systems scored against each annotator
                                   and against the sentences where they agree
  --no-sentences                   print scores only, no sentence text
  --csv annotation_sheet.csv  --seed 1  --model mistral-7b-v0.3
  --videos pilot_clip.mp4 clip3_fwc.mp4

Usage:
    python score_annotation.py
    python score_annotation.py --judge llm_judge_heldout.json --csv2 annotation_sheet_2.csv
"""
import argparse, csv, hashlib, io, json, re, sys
from collections import Counter

LABELS = ["supported", "hard_error", "soft_issue", "not_checkable"]
VLABELS = ["hard", "soft", "none"]
CONDS = ["unconstrained", "structured", "verified", "full"]
FREEZE = "verifier_freeze.txt"


def check_freeze():
    try:
        lines = open(FREEZE, encoding="utf-8").read().splitlines()
    except FileNotFoundError:
        sys.exit(f"STOP: {FREEZE} not found")
    pinned = [l.split() for l in lines if re.match(r"^[0-9a-f]{64}\s+\S", l)]
    if {f for _, f in pinned} != {"claim_parser.py", "claim_schema.py"}:
        sys.exit(f"STOP: {FREEZE} does not pin claim_parser.py and claim_schema.py")
    for digest, f in pinned:
        now = hashlib.sha256(open(f, "rb").read()).hexdigest()
        if now != digest:
            sys.exit(f"STOP: {f} has changed since the freeze\n  frozen  {digest}\n  now     {now}\n"
                     "The verifier must be the frozen one. Restore it, or re-freeze and "
                     "re-annotate a fresh held-out set.")
        print(f"freeze OK  {f}  {digest[:16]}...")


def read_sheet(path):
    raw = open(path, "rb").read()
    # Accept sheets saved by Excel (UTF-8 with BOM or Windows-1252, comma or semicolon).
    for enc in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.splitlines()[0] if text else ""
    delim = ";" if first.count(";") > first.count(",") else ","
    rows = list(csv.DictReader(io.StringIO(text), delimiter=delim))
    need = {"id", "sentence", "label", "error_type", "notes"}
    if not rows or not need <= set(rows[0]):
        sys.exit(f"STOP: {path} must have the columns id, clip, condition, sentence, label, error_type, notes")
    return rows


def norm(s):
    return re.sub(r"\s+", " ", (s or "")).strip()


def flag(h):
    """human or judge label -> hard / soft / none"""
    return "hard" if h == "hard_error" else ("soft" if h == "soft_issue" else "none")


# Cohen's kappa: observed agreement corrected for chance agreement.
def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan"), float("nan")
    po = sum(x == y for x, y in pairs) / n
    c1, c2 = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(c1[k] * c2[k] for k in set(c1) | set(c2)) / (n * n)
    return po, ((po - pe) / (1 - pe) if pe < 1 else float("nan"))


def prf(pairs, human_pos, sys_pos):
    """pairs: (human_label, system_flag)."""
    tp = sum(1 for h, s in pairs if human_pos(h) and sys_pos(s))
    fp = sum(1 for h, s in pairs if not human_pos(h) and sys_pos(s))
    fn = sum(1 for h, s in pairs if human_pos(h) and not sys_pos(s))
    tn = len(pairs) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else float("nan")
    return tp, fp, fn, tn, prec, rec, f1


TASKS = [("flagged (hard_error|soft_issue)", lambda h: h in ("hard_error", "soft_issue"),
          lambda v: v != "none"),
         ("hard errors (hard_error vs hard)", lambda h: h == "hard_error", lambda v: v == "hard"),
         ("soft only (soft_issue vs soft)", lambda h: h == "soft_issue", lambda v: v == "soft")]


def print_prf(pairs, tasks=TASKS):
    for name, hp, sp in tasks:
        tp, fp, fn, tn, p, r, f = prf(pairs, hp, sp)
        print(f"{name:34s} TP {tp:3d}  FP {fp:3d}  FN {fn:3d}  TN {tn:3d}   "
              f"precision {p:.3f}  recall {r:.3f}  F1 {f:.3f}")


def print_cm(pairs, sysname):
    cm = Counter(pairs)
    print(f"SENTENCE-LEVEL CONFUSION MATRIX (rows: human, columns: {sysname})")
    print(f"{'':16s}" + "".join(f"{v:>8s}" for v in VLABELS) + f"{'total':>8s}")
    for h in LABELS:
        print(f"{h:16s}" + "".join(f"{cm[(h, v)]:8d}" for v in VLABELS)
              + f"{sum(cm[(h, v)] for v in VLABELS):8d}")
    print(f"{'total':16s}" + "".join(f"{sum(cm[(h, v)] for h in LABELS):8d}" for v in VLABELS)
          + f"{len(pairs):8d}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="annotation_sheet.csv")
    p.add_argument("--csv2", default=None, help="second annotator's sheet")
    p.add_argument("--judge", default=None, help="LLM-judge output for the held-out set")
    p.add_argument("--no-sentences", action="store_true", help="scores only, no sentence text")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--model", default="mistral-7b-v0.3")
    p.add_argument("--videos", nargs="+", default=["pilot_clip.mp4", "clip3_fwc.mp4"])
    a = p.parse_args()

    check_freeze()
    from make_annotation_sheet import select_reports, sentence_rows   # after the freeze check
    from claim_parser import parse_report
    from claim_schema import verify_report
    from reverify_saved import evidence_from_json
    from build_condition_table import categorize

    sheet = {norm(r["id"]): r for r in read_sheet(a.csv)}
    runs = select_reports(a.model, a.seed, a.videos)
    expected = sentence_rows(runs)

    # --- the sheet must be the one built from these reports, fully labelled
    # Stop unless every sentence is present, unchanged and labelled.
    def validate(sh, path):
        problems = []
        ids = {rid for rid, *_ in expected}
        for rid in sorted(set(sh) - ids):
            problems.append(f"{rid}: id not in the reports")
        for rid, _, _, sent, _, _ in expected:
            row = sh.get(rid)
            if row is None:
                problems.append(f"{rid}: missing from the sheet")
                continue
            if norm(row["sentence"]) != norm(sent):
                problems.append(f"{rid}: sentence text differs from the report")
            lab = norm(row["label"]).lower()
            if lab not in LABELS:
                problems.append(f"{rid}: label {row['label']!r} is not one of {LABELS}")
        if problems:
            print(f"STOP: {len(problems)} problem(s) in {path}:")
            for x in problems[:40]:
                print("  " + x)
            if len(problems) > 40:
                print(f"  ... and {len(problems) - 40} more")
            sys.exit(1)

    validate(sheet, a.csv)
    sheet2 = None
    if a.csv2:
        sheet2 = {norm(r["id"]): r for r in read_sheet(a.csv2)}
        validate(sheet2, a.csv2)

    # --- verifier label per sentence (claims carry their sentence text, in order)
    vlab, vwhy = {}, {}
    for r in runs:
        ev = evidence_from_json(r["evidence"])
        claims = parse_report(r["report"], ev)
        results = verify_report(claims, ev)
        sents = [(rid, s) for rid, _, _, s, run, _ in expected if run is r]
        ptr = 0
        for c, x in zip(claims, results):
            while ptr < len(sents) and sents[ptr][1] != c.text:
                ptr += 1
            if ptr == len(sents):
                sys.exit(f"STOP: a claim's sentence was not found in the split of "
                         f"{r['video']} / {r['condition']}: {c.text[:80]!r}")
            rid = sents[ptr][0]
            if not x.supported:
                vwhy.setdefault(rid, []).append(f"{x.severity}: {categorize(x.reason)} ({x.reason})")
                vlab[rid] = "hard" if (x.severity == "fail" or vlab.get(rid) == "hard") else "soft"

    # --- LLM judge label per sentence
    jlab, jraw, j_unparsed = {}, {}, 0
    if a.judge:
        jd = {(e["model"], e["video"], e["condition"], e["seed"]): e for e in json.load(open(a.judge))}
        for r in runs:
            e = jd.get((r["model"], r["video"], r["condition"], r["seed"]))
            rids = [rid for rid, _, _, _, run, _ in expected if run is r]
            if e is None:
                sys.exit(f"STOP: {a.judge} has no entry for {r['video']} / {r['condition']}")
            if len(e["labels"]) != len(rids):
                sys.exit(f"STOP: {a.judge} has {len(e['labels'])} labels for {r['video']} / "
                         f"{r['condition']}, the report has {len(rids)} sentences")
            for rid, lab in zip(rids, e["labels"]):
                j_unparsed += lab["label"] == "unparsed"
                jlab[rid] = flag(lab["label"])          # unparsed -> none (not flagged)
                jraw[rid] = lab["label"] + (f" ({lab['error_type']})" if lab.get("error_type") else "")

    h1 = {rid: norm(sheet[rid]["label"]).lower() for rid, *_ in expected}
    h2 = {rid: norm(sheet2[rid]["label"]).lower() for rid, *_ in expected} if sheet2 else None
    ids = [rid for rid, *_ in expected]
    meta = {rid: (clip, cond, sent) for rid, clip, cond, sent, _, _ in expected}
    systems = [("verifier", {rid: vlab.get(rid, "none") for rid in ids})]
    if a.judge:
        systems.append(("LLM judge", jlab))

    print(f"\n{len(ids)} sentences, {len(runs)} reports ({a.model}, seed {a.seed})")
    if a.judge:
        print(f"LLM judge: {a.judge}" + (f" ({j_unparsed} unparsed sentences counted as not flagged)"
                                         if j_unparsed else ""))

    # --- each system against annotator 1
    for name, sl in systems:
        pairs = [(h1[rid], sl[rid]) for rid in ids]
        print(f"\n{'=' * 30} {name.upper()} vs annotator 1 ({a.csv}) {'=' * 30}\n")
        print_cm(pairs, name)
        print("\nPRECISION / RECALL")
        print_prf(pairs)
        for cond in CONDS:
            sub = [rid for rid in ids if meta[rid][1] == cond]
            hh = sum(h1[r] == "hard_error" for r in sub)
            vh = sum(sl[r] == "hard" for r in sub)
            hf = sum(h1[r] in ("hard_error", "soft_issue") for r in sub)
            vf = sum(sl[r] != "none" for r in sub)
            print(f"  {cond:14s} sentences {len(sub):3d}   flagged human {hf:3d} / {name} {vf:3d}"
                  f"   hard human {hh:3d} / {name} {vh:3d}")
        n_dis = sum(flag(h1[rid]) != sl[rid] for rid in ids)
        print(f"\nsentences where {name} and annotator 1 disagree (hard/soft/none): {n_dis} of {len(ids)}")

    # --- side-by-side summary
    def summary(human, subset, title):
        print(f"\n{title}  ({len(subset)} sentences)")
        print(f"  {'system':12s}{'flag P':>8s}{'flag R':>8s}{'flag F1':>8s}{'hard P':>8s}"
              f"{'hard R':>8s}{'hard F1':>8s}{'disagree':>10s}")
        for name, sl in systems:
            pairs = [(human[rid], sl[rid]) for rid in subset]
            f = prf(pairs, TASKS[0][1], TASKS[0][2])
            hd = prf(pairs, TASKS[1][1], TASKS[1][2])
            dis = sum(flag(human[rid]) != sl[rid] for rid in subset)
            print(f"  {name:12s}{f[4]:8.3f}{f[5]:8.3f}{f[6]:8.3f}{hd[4]:8.3f}{hd[5]:8.3f}{hd[6]:8.3f}{dis:10d}")

    print(f"\n{'=' * 30} SUMMARY {'=' * 30}")
    summary(h1, ids, "against annotator 1")

    # --- second annotator
    if h2 is not None:
        print(f"\n{'=' * 30} INTER-ANNOTATOR AGREEMENT {'=' * 30}")
        print(f"(rows: annotator 1 = {a.csv}, columns: annotator 2 = {a.csv2})")
        cm2 = Counter((h1[r], h2[r]) for r in ids)
        print(f"{'':16s}" + "".join(f"{l[:13]:>14s}" for l in LABELS))
        for h in LABELS:
            print(f"{h:16s}" + "".join(f"{cm2[(h, l)]:14d}" for l in LABELS))
        for name, f in [("4 labels", lambda x: x), ("hard / soft / none", flag),
                        ("flagged vs not", lambda x: flag(x) != "none")]:
            po, k = kappa([(f(h1[r]), f(h2[r])) for r in ids])
            print(f"  {name:20s} observed agreement {po:.3f}   Cohen's kappa {k:.3f}")
        agreed = [r for r in ids if flag(h1[r]) == flag(h2[r])]
        summary(h2, ids, "against annotator 2")
        summary(h1, agreed, "against the sentences where both annotators agree (hard/soft/none)")
        if not a.no_sentences:
            print("\nSentences the annotators labelled differently:")
            for r in ids:
                if h1[r] != h2[r]:
                    print(f"   [{r}] {h1[r]} vs {h2[r]}: {meta[r][2][:110]}")

    # --- disagreements with annotator 1
    if a.no_sentences:
        return
    for name, sl in systems:
        dis = [rid for rid in ids if flag(h1[rid]) != sl[rid]]
        print(f"\nDISAGREEMENTS, annotator 1 vs {name} ({len(dis)})")
        for rid in dis:
            clip, cond, sent = meta[rid]
            et = norm(sheet[rid]["error_type"])
            notes = norm(sheet[rid]["notes"])
            print(f"\n[{rid}] clip {clip} / {cond}   human: {h1[rid]}{' (' + et + ')' if et else ''}"
                  f"   {name}: {sl[rid]}")
            print(f"   {sent}")
            if name == "verifier":
                for w in vwhy.get(rid, []):
                    print(f"   verifier -> {w}")
            else:
                print(f"   judge    -> {jraw.get(rid, '')}")
            if notes:
                print(f"   notes    -> {notes}")


if __name__ == "__main__":
    main()
