"""
RELEASE HEADER
Purpose : Claim-level verdict figure for both clips: each sentence of the
          'full' report in a box coloured by its verdict.
Inputs  : pipeline_results.json, videos + detector weights
Outputs : fig_claims.png
Run     : python make_fig_claims.py
Paper   : Figure 2.
------------------------------------------------------------------------
Figure 2: full-width claim boxes for both case-study clips, each claim
wrapped to fit within ~3-4 lines. Text width is measured against the
actual rendered font, not guessed, since a guessed character count
overflowed the page in earlier attempts.

Reads reports from pipeline_results.json (the canonical, already-verified
stable run -- see project notes: confirmed identical across 4 repeated
generations via sample_variance.py). Does NOT regenerate.

Usage: python make_fig_claims.py
"""
import json, textwrap
import matplotlib.pyplot as plt

from evidence_bridge import run_survey
from claim_parser import parse_report, split_sentences
from claim_schema import verify_report

WEIGHTS = "runs/detect/runs_ablation/yolo26s/weights/best.pt"
CONF_THR = 0.55
CLIPS = [("pilot_clip.mp4", "Clip A (SEAMAP-SA)"),
         ("clip3_fwc.mp4", "Clip B (FWC FIM)")]

TOTAL_WIDTH_IN = 5.1
FONT_SIZE = 9.5
LINE_H_IN = 0.185
MAX_LINES = 4  # per request: cap each claim box at 3-4 lines

COLOR_OK = "#c8e6c9"
COLOR_WARN = "#ffe0b2"
COLOR_FAIL = "#ffcdd2"
COLOR_NA = "#eeeeee"


# Colour per sentence from the verdicts of the claims parsed from it.
def classify_sentences(report_text, claims, results):
    sentences = split_sentences(report_text)
    claim_by_text = {}
    for c, r in zip(claims, results):
        claim_by_text.setdefault(c.text, []).append(r)
    colored = []
    for s in sentences:
        rs = claim_by_text.get(s)
        if not rs:
            colored.append((s, COLOR_NA)); continue
        if any(not r.supported and r.severity != "warn" for r in rs):
            colored.append((s, COLOR_FAIL))
        elif any(not r.supported for r in rs):
            colored.append((s, COLOR_WARN))
        else:
            colored.append((s, COLOR_OK))
    return colored


def measure_max_chars_per_line(fig, avail_width_in, fontsize):
    sample = "The quick brown fox jumps over the lazy dog, 0123456789."
    t = fig.text(0, 0, sample, fontsize=fontsize)
    fig.canvas.draw()
    bbox = t.get_window_extent(renderer=fig.canvas.get_renderer())
    t.remove()
    px_per_char = bbox.width / len(sample)
    avail_px = avail_width_in * fig.dpi
    return max(10, int(avail_px / px_per_char))


def get_colored_sentences(video):
    ev = run_survey(video, WEIGHTS, CONF_THR)
    saved = json.load(open("pipeline_results.json"))
    match = [r for r in saved if r["video"] == video and r["condition"] == "full"]
    if not match:
        raise RuntimeError(f"no saved 'full' result for {video} in pipeline_results.json")
    report = match[-1]["report"]
    claims = parse_report(report, ev)
    results = verify_report(claims, ev)
    return classify_sentences(report, claims, results)


def main():
    probe = plt.figure(figsize=(TOTAL_WIDTH_IN, 1))
    max_chars = measure_max_chars_per_line(probe, TOTAL_WIDTH_IN - 0.2, FONT_SIZE)
    plt.close(probe)
    print(f"measured wrap width: {max_chars} chars at {FONT_SIZE}pt "
          f"across {TOTAL_WIDTH_IN}in")

    entries = []  # (kind, payload) where kind is "header" or ("sentence", lines, color)
    overflow_warnings = []
    for video, label in CLIPS:
        print(f"processing {video}...")
        colored = get_colored_sentences(video)

        # Per-clip breakdown, matching Table 3's four columns exactly --
        # printed here so the figure and the table numbers can never
        # silently diverge again (this was the root cause of the last
        # round of paper/figure mismatches).
        n_ok = sum(1 for _, c in colored if c == COLOR_OK)
        n_warn = sum(1 for _, c in colored if c == COLOR_WARN)
        n_fail = sum(1 for _, c in colored if c == COLOR_FAIL)
        n_na = sum(1 for _, c in colored if c == COLOR_NA)
        print(f"  {label}: {len(colored)} total -- "
              f"{n_ok} supported, {n_warn} warn, {n_fail} hard-fail, "
              f"{n_na} not-checkable")

        entries.append(("header", label))
        for sent, color in colored:
            lines = textwrap.wrap(sent, max_chars) or [sent]
            if len(lines) > MAX_LINES:
                overflow_warnings.append((video, sent[:60] + "...", len(lines)))
            entries.append(("sentence", lines, color))

    if overflow_warnings:
        print(f"\n!! {len(overflow_warnings)} claim(s) exceed {MAX_LINES} lines "
              f"even after wrapping -- these will render taller than requested:")
        for video, snippet, n in overflow_warnings:
            print(f"   {video}: {n} lines -- \"{snippet}\"")

    header_h_in = 0.28
    total_h_in = 0.2
    for kind, *rest in entries:
        if kind == "header":
            total_h_in += header_h_in
        else:
            lines = rest[0]
            total_h_in += len(lines) * LINE_H_IN + 0.06

    legend_h_in = 0.35
    fig_h = total_h_in + legend_h_in
    fig = plt.figure(figsize=(TOTAL_WIDTH_IN, fig_h))
    ax = fig.add_axes([0.0, legend_h_in / fig_h, 1.0, total_h_in / fig_h])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, total_h_in)

    y = total_h_in
    for kind, *rest in entries:
        if kind == "header":
            label = rest[0]
            y -= header_h_in
            ax.text(0.0, y + header_h_in * 0.5, label, fontsize=11,
                    fontweight="bold", va="center", ha="left")
        else:
            lines, color = rest
            h = len(lines) * LINE_H_IN + 0.06
            y -= h
            ax.text(0.01, y + h - LINE_H_IN * 0.4, "\n".join(lines),
                    fontsize=FONT_SIZE, va="top", ha="left", linespacing=1.3,
                    bbox=dict(facecolor=color, edgecolor="none", pad=3,
                              boxstyle="round,pad=0.2"))

    from matplotlib.patches import Patch
    ax_leg = fig.add_axes([0.0, 0.0, 1.0, legend_h_in / fig_h])
    ax_leg.axis("off")
    handles = [
        Patch(facecolor=COLOR_OK, edgecolor="none", label="Supported"),
        Patch(facecolor=COLOR_WARN, edgecolor="none", label="Soft warn"),
        Patch(facecolor=COLOR_FAIL, edgecolor="none", label="Hard failure"),
        Patch(facecolor=COLOR_NA, edgecolor="none", label="Not checkable"),
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=4, frameon=False, fontsize=9)

    out = "fig_claims.png"
    plt.savefig(out, dpi=220)
    print(f"wrote {out} ({TOTAL_WIDTH_IN}in x {fig_h:.2f}in)")
    print("\nCopy the per-clip breakdown lines above directly into Table 3 --"
          " do not hand-transcribe or reuse numbers from an earlier run.")


if __name__ == "__main__":
    main()