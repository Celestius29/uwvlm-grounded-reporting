"""
RELEASE HEADER
Purpose : Build the blind annotation sheet: the held-out reports (Mistral,
          seed 1, 2 clips x 4 conditions) split into sentences with the
          verifier's own splitter; no model name, no verifier output. Also
          writes the plain-language evidence files the annotators use.
Inputs  : pipeline_results_models.json
Outputs : annotation_sheet.csv, evidence_clipA.txt, evidence_clipB.txt
Run     : python make_annotation_sheet.py
Paper   : Human evaluation of the verifier (annotation set).
------------------------------------------------------------------------
Build the blind human-annotation sheet for the held-out verifier evaluation.

Takes the Mistral seed-1 reports (4 conditions x 2 clips), splits each into
sentences with the parser's own splitter (claim_parser.split_sentences, the
same split the verifier uses), and writes

    annotation_sheet.csv   id, clip, condition, sentence, label, error_type, notes
                           (label / error_type / notes empty; no model name,
                           no verifier output)
    evidence_clipA.txt     the evidence record of each clip in plain words
    evidence_clipB.txt

Labels are defined in annotation_guide.md. Score the filled sheet with
score_annotation.py.

Usage:
    python make_annotation_sheet.py
Options (defaults are the held-out annotation set):
    --seed 1  --model mistral-7b-v0.3  --videos pilot_clip.mp4 clip3_fwc.mp4  --out-dir .
An existing annotation_sheet.csv is never overwritten (it may hold your labels).
"""
import argparse, csv, os, sys

from claim_parser import split_sentences
from reverify_saved import evidence_from_json

RESULTS = "pipeline_results_models.json"
CONDITIONS = ["unconstrained", "structured", "verified", "full"]
CLIPS = {"pilot_clip.mp4": "A", "clip3_fwc.mp4": "B"}
COLUMNS = ["id", "clip", "condition", "sentence", "label", "error_type", "notes"]


def select_reports(model, seed, videos):
    """The runs to annotate, in a fixed order (clip, then condition). Selection
    happens before any report text is used, so nothing outside the set is read."""
    import json
    runs = [r for r in json.load(open(RESULTS))
            if r["model"] == model and r["seed"] == seed and r["video"] in videos]
    runs.sort(key=lambda r: (list(CLIPS).index(r["video"]), CONDITIONS.index(r["condition"])))
    want = {(v, c) for v in videos for c in CONDITIONS}
    got = {(r["video"], r["condition"]) for r in runs}
    if got != want or len(runs) != len(want):
        missing = sorted(want - got)
        sys.exit(f"expected {len(want)} reports ({model}, seed {seed}), found {len(runs)}; "
                 f"missing: {missing}. Has the full run finished?")
    return runs


def sentence_rows(runs):
    """(id, clip, condition, sentence, run, sentence_index) for every sentence."""
    rows = []
    for r in runs:
        clip = CLIPS[r["video"]]
        rep = CONDITIONS.index(r["condition"]) + 1
        for i, s in enumerate(split_sentences(r["report"]), 1):
            rows.append((f"{clip}{rep}-{i:02d}", clip, r["condition"], s, r, i - 1))
    return rows


# Evidence record in plain words; the same text goes to annotators and to the LLM judge.
def evidence_text(ev, clip, video):
    total = sum(s.count_unique_tracks for s in ev.species)
    out = [f"Clip {clip} ({video}): evidence record given to the report generator",
           "=" * 72, "",
           "Every report about this clip was written from this record and nothing else.",
           "A statement is supported only if it agrees with the record below.", "",
           f"TAXA DETECTED ({len(ev.species)})", ""]
    for n, s in enumerate(ev.species, 1):
        share = s.count_unique_tracks / total if total else 0
        out.append(f"{n}. {s.taxon}")
        if s.rank == "species":
            out.append("   Identified to SPECIES level.")
        else:
            out.append(f"   Identified only to {s.rank.upper()} level.")
            if s.backed_off_from:
                cands = [s.backed_off_from] + [c for c in (s.other_candidates or []) if c]
                out.append(f"   The detector's best species guess was {' / '.join(cands)}, but it was")
                out.append(f"   NOT accepted ({s.backoff_reason}). A sentence that says this species")
                out.append("   was present, even with 'likely', asserts a finer rank than the record.")
        out.append(f"   Unique tracks (individuals followed over time): {s.count_unique_tracks}"
                   f"  ({share:.0%} of all {total} tracks)")
        out.append(f"   Most individuals seen in any single frame (MaxN): {s.count_max_frame}")
        out.append(f"   Frames in which it was present: {s.frames_present}")
        out.append(f"   Detection confidence: mean {s.conf_mean:.2f}, lowest {s.conf_min:.2f}")
        out.append("")
    d = ev.diversity
    out += ["COMMUNITY STATISTICS", "",
            f"   Species richness (number of taxa above): {d.richness}",
            f"   Shannon diversity index: {d.shannon:.2f}",
            f"   Simpson index: {d.simpson:.2f}   (in the record, not shown to the generator)",
            f"   Dominant taxon: {d.dominance_taxon}, {d.dominance_frac:.1%} of all unique tracks",
            "",
            "COVERAGE", "",
            f"   Low-confidence detections: {ev.coverage_low_conf_frac:.0%} of all detections",
            f"   Frames dropped: {ev.coverage_frames_dropped}",
            "",
            "Numbers: a value stated as 'approximately' or rounded to the precision shown",
            "here counts as correct (e.g. 35% for 34.8%, 1.47 for 1.473).",
            "Common names are NOT listed here on purpose: judge them against FishBase or",
            "your own knowledge (see annotation_guide.md)."]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--model", default="mistral-7b-v0.3")
    p.add_argument("--videos", nargs="+", default=list(CLIPS))
    p.add_argument("--out-dir", default=".")
    a = p.parse_args()

    sheet = os.path.join(a.out_dir, "annotation_sheet.csv")
    # Never overwrite a sheet that may already hold labels.
    if os.path.exists(sheet):
        sys.exit(f"{sheet} already exists (it may hold your labels); not overwritten. "
                 "Move or rename it first if you really want a fresh sheet.")

    runs = select_reports(a.model, a.seed, a.videos)
    rows = sentence_rows(runs)
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:   # BOM: Excel opens UTF-8 correctly
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for rid, clip, cond, sent, _, _ in rows:
            w.writerow([rid, clip, cond, sent, "", "", ""])

    for video in a.videos:
        clip = CLIPS[video]
        ev = evidence_from_json(next(r for r in runs if r["video"] == video)["evidence"])
        path = os.path.join(a.out_dir, f"evidence_clip{clip}.txt")
        open(path, "w", encoding="utf-8").write(evidence_text(ev, clip, video))
        print(f"wrote {path}")

    per = {}
    for _, clip, cond, *_ in rows:
        per[(clip, cond)] = per.get((clip, cond), 0) + 1
    print(f"wrote {sheet}: {len(rows)} sentences from {len(runs)} reports")
    for (clip, cond), n in per.items():
        print(f"   clip {clip}  {cond:14s} {n:3d} sentences")


if __name__ == "__main__":
    main()
