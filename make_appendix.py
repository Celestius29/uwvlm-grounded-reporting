"""
RELEASE HEADER
Purpose : LaTeX appendix tables: every sentence of the seed-42 'full' reports of
          both clips with the verifier's verdict and reason.
Inputs  : pipeline_results.json, videos + detector weights (evidence recomputed)
Outputs : appendix_reports.tex
Run     : python make_appendix.py
Paper   : Appendix tables (case-study reports sentence by sentence).
------------------------------------------------------------------------
Write appendix_reports.tex: every sentence of the saved 'full' reports of both
clips, with the verifier's verdict and, for any sentence that is not
supported, the reason. Reads pipeline_results.json; never regenerates text,
so the tables always agree with Table 3 and the figures.

Usage: python make_appendix.py
Then compile the paper; it \\input's appendix_reports.tex.
"""
import json
from collections import Counter

WEIGHTS = "runs/detect/runs_ablation/yolo26s/weights/best.pt"
CONF_THR = 0.55
CLIPS = [("pilot_clip.mp4", "A", "SEAMAP-SA"), ("clip3_fwc.mp4", "B", "FWC FIM")]


def esc(t):
    out = []
    for ch in t:
        out.append({"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_\allowbreak{}",
                    "=": r"=\allowbreak{}", "/": r"/\allowbreak{}",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                    "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}.get(ch, ch))
    return "".join(out)


# Sentence -> verdict: hard failure, soft warning, supported or not checkable.
def verdicts(ev, report):
    from claim_parser import parse_report, split_sentences
    from claim_schema import verify_report
    claims = parse_report(report, ev)
    results = verify_report(claims, ev)
    by = {}
    for c, r in zip(claims, results):
        by.setdefault(c.text, []).append(r)
    rows = []
    for i, s in enumerate(split_sentences(report), 1):
        rs = by.get(s)
        if not rs:
            rows.append((i, s, "Not checkable", "no checkable claim in the sentence"))
            continue
        bad = [r for r in rs if not r.supported]
        hard = [r for r in bad if r.severity != "warn"]
        if hard:
            rows.append((i, s, "Hard failure", hard[0].reason))
        elif bad:
            rows.append((i, s, "Soft warning", bad[0].reason))
        else:
            rows.append((i, s, "Supported", ""))
    return rows


def table(label, name, rows):
    n = Counter(v for _, _, v, _ in rows)
    out = [f"\\subsection*{{Clip~{label} ({name})}}",
           f"{len(rows)} sentences: {n['Supported']} supported, {n['Soft warning']} soft "
           f"warnings, {n['Hard failure']} hard failures, {n['Not checkable']} not checkable.\n",
           "\\footnotesize\\setlength{\\tabcolsep}{3pt}",
           "\\begin{longtable}{>{\\raggedright\\arraybackslash}p{0.5cm}"
           ">{\\raggedright\\arraybackslash}p{1.7cm}"
           ">{\\raggedright\\arraybackslash}p{5.9cm}"
           ">{\\raggedright\\arraybackslash}p{3.2cm}}",
           f"\\caption{{Clip~{label}: every sentence of the generated report (full condition), "
           f"with the verifier's verdict and reason.}}\\label{{tab:app{label}}}\\\\",
           "\\toprule No. & Verdict & Sentence & Reason \\\\ \\midrule \\endfirsthead",
           "\\toprule No. & Verdict & Sentence & Reason \\\\ \\midrule \\endhead",
           "\\bottomrule \\endfoot"]
    for i, s, v, why in rows:
        out.append(f"{i} & {v} & {esc(s)} & {esc(why)} \\\\")
    out += ["\\end{longtable}", "\\normalsize\n"]
    return "\n".join(out)


def main():
    from evidence_bridge import run_survey
    saved = json.load(open("pipeline_results.json"))
    parts = ["Tables~\\ref{tab:appA} and~\\ref{tab:appB} list every sentence of the two "
             "generated reports analysed in Section~\\ref{sec:casestudy}, with the verifier's "
             "verdict and, for any sentence that is not supported, the reason.\n"]
    for video, label, name in CLIPS:
        ev = run_survey(video, WEIGHTS, CONF_THR)
        match = [r for r in saved if r["video"] == video and r["condition"] == "full"]
        report = match[-1]["report"]
        rows = verdicts(ev, report)
        parts.append(table(label, name, rows))
        print(f"Clip {label}: {len(rows)} sentences", dict(Counter(v for _, _, v, _ in rows)))
    open("appendix_reports.tex", "w", encoding="utf-8").write("\n".join(parts))
    print("wrote appendix_reports.tex")


if __name__ == "__main__":
    main()
