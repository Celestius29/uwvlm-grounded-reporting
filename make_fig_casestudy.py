"""
RELEASE HEADER
Purpose : Case-study figure for one clip: a detection frame next to the
          generated report, each sentence coloured by its verification outcome.
Inputs  : video, detector weights, pipeline_results.json (saved report; never regenerated)
Outputs : PNG (default fig_casestudy_<label>.png, or --out)
Run     : python make_fig_casestudy.py pilot_clip.mp4 A --out clip_a.png
          python make_fig_casestudy.py clip3_fwc.mp4 B --frame-idx 665 --out clip_b.png
Paper   : Case-study figures (Clip A, Clip B).
------------------------------------------------------------------------
Case-study composite for one clip: a detection frame on the left, the
generated report on the right with each sentence coloured by its
verification outcome. Reads the SAVED report from pipeline_results.json
(it never regenerates text), so the figure always matches Table 3.

Usage:
    python make_fig_casestudy.py pilot_clip.mp4 A
    python make_fig_casestudy.py clip3_fwc.mp4 B --frame-sec 14
    python make_fig_casestudy.py clip3_fwc.mp4 B --frame-idx 420 --out clip_b.png

Without --frame-sec / --frame-idx the frame is chosen automatically
(several detections, little box overlap). Check the result by eye: a frame
with visible fish that are not boxed is a poor example.
"""
import argparse, json, os, textwrap
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

WEIGHTS = "runs/detect/runs_ablation/yolo26s/weights/best.pt"
CONF_THR = 0.55
TOTAL_WIDTH_IN = 5.1
IMG_FRAC = 0.34
GAP_IN = 0.15
FONT_SIZE = 9.5
LINE_H_IN = 0.185
TEXT_PAD_IN = 0.08
TITLES = {"A": "Clip A (SEAMAP-SA)", "B": "Clip B (FWC FIM)"}

COLOR_OK, COLOR_WARN, COLOR_FAIL, COLOR_NA = "#c8e6c9", "#ffe0b2", "#ffcdd2", "#eeeeee"


# ------------------------------------------------------------ frame
def _plot(model, frame):
    import cv2
    r = model.predict(frame, conf=0.35, imgsz=1280, verbose=False)[0]
    return cv2.cvtColor(r.plot(line_width=2, font_size=12), cv2.COLOR_BGR2RGB), r


def frame_at(video, sec=None, idx=None):
    import cv2
    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    cap = cv2.VideoCapture(video)
    if sec is not None:
        # seek by frame index, not by time: OpenCV's time-based seek can land
        # on a different frame than the one at that second
        fps = cap.get(cv2.CAP_PROP_FPS)
        idx = int(sec * fps)  # truncate, as in the earlier check_14s command
        print(f"  {sec} s at {fps:.2f} fps -> frame index {idx}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read the requested frame from {video}")
    img, r = _plot(model, frame)
    n = 0 if r.boxes is None else len(r.boxes)
    print(f"  frame index {idx}: {n} detections")
    if n == 0:
        print("  !! no detections in this frame -- try a nearby --frame-sec or a --frame-idx")
    return img


def _overlap(xyxy):
    tot = 0.0
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = xyxy[i]
        for j in range(i + 1, len(xyxy)):
            a, b, c, d = xyxy[j]
            iw, ih = max(0, min(x2, c) - max(x1, a)), max(0, min(y2, d) - max(y1, b))
            u = (x2 - x1) * (y2 - y1) + (c - a) * (d - b) - iw * ih
            tot += (iw * ih) / u if u > 0 else 0
    return tot


# Pick a frame with several detections and little box overlap.
def auto_frame(video, max_scan=900, stride=5):
    import cv2
    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    best = None
    for idx in range(0, min(total, max_scan), stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        img, r = _plot(model, frame)
        n = 0 if r.boxes is None else len(r.boxes)
        if n == 0:
            continue
        score = n - 3 * _overlap(r.boxes.xyxy.tolist())
        if best is None or score > best[0]:
            best = (score, idx, img, n)
    cap.release()
    if best is None:
        raise RuntimeError(f"no detections found in {video}")
    print(f"  auto-selected frame {best[1]} with {best[3]} detections")
    return best[2]


# ------------------------------------------------------------ report
def colored_sentences(video, label):
    from evidence_bridge import run_survey
    from claim_parser import parse_report, split_sentences
    from claim_schema import verify_report
    ev = run_survey(video, WEIGHTS, CONF_THR)
    saved = json.load(open("pipeline_results.json"))
    match = [r for r in saved if r["video"] == video and r["condition"] == "full"]
    if not match:
        raise RuntimeError(f"no saved 'full' result for {video} in pipeline_results.json")
    report = match[-1]["report"]
    claims = parse_report(report, ev)
    results = verify_report(claims, ev)
    by = {}
    for c, r in zip(claims, results):
        by.setdefault(c.text, []).append(r)
    out = []
    for s in split_sentences(report):
        rs = by.get(s)
        if not rs:
            out.append((s, COLOR_NA))
        elif any(not r.supported and r.severity != "warn" for r in rs):
            out.append((s, COLOR_FAIL))
        elif any(not r.supported for r in rs):
            out.append((s, COLOR_WARN))
        else:
            out.append((s, COLOR_OK))
    return out


# ------------------------------------------------------------ drawing
# Wrap width measured from the rendered font, so text never overflows.
def max_chars(avail_in, font):
    fig = plt.figure(figsize=(TOTAL_WIDTH_IN, 1))
    sample = "The quick brown fox jumps over the lazy dog, 0123456789."
    t = fig.text(0, 0, sample, fontsize=font)
    fig.canvas.draw()
    w = t.get_window_extent(renderer=fig.canvas.get_renderer()).width
    plt.close(fig)
    return max(10, int(avail_in * 100 / (w / len(sample))))  # fig dpi is 100


PRESETS = {
    # width_in, image fraction, font size, line height (inches)
    "narrow": (5.1, 0.34, 9.5, 0.185),
    "wide": (11.0, 0.44, 8.0, 0.150),
    "flagged": (8.0, 0.46, 9.5, 0.170),
}


def render_composite(frame_img, colored, title, out, preset="narrow", omitted=0):
    global TOTAL_WIDTH_IN, IMG_FRAC, FONT_SIZE, LINE_H_IN
    TOTAL_WIDTH_IN, IMG_FRAC, FONT_SIZE, LINE_H_IN = PRESETS[preset]
    wrap = max_chars(TOTAL_WIDTH_IN * (1 - IMG_FRAC) - GAP_IN - 2 * TEXT_PAD_IN, FONT_SIZE)
    wrapped = [(textwrap.wrap(s, wrap) or [s], c) for s, c in colored]
    total_lines = sum(len(l) + 0.6 for l, _ in wrapped) + (1.4 if omitted else 0)  # room for the note
    text_h = total_lines * LINE_H_IN
    ih, iw = frame_img.shape[:2]
    img_w = IMG_FRAC * TOTAL_WIDTH_IN
    img_h = img_w * ih / iw
    legend_h = 0.4
    fig_h = max(text_h, img_h + 0.35) + legend_h + 0.1
    fig = plt.figure(figsize=(TOTAL_WIDTH_IN, fig_h))

    ax_t = fig.add_axes([0, (fig_h - 0.28) / fig_h, 1.0, 0.28 / fig_h])
    ax_t.axis("off")
    ax_t.text(0.0, 0.5, title, fontsize=11, fontweight="bold", va="center")

    top = fig_h - 0.3
    ax_i = fig.add_axes([0, (top - img_h) / fig_h, IMG_FRAC, img_h / fig_h])
    ax_i.imshow(frame_img)
    ax_i.axis("off")

    x0 = IMG_FRAC + GAP_IN / TOTAL_WIDTH_IN
    ax = fig.add_axes([x0, legend_h / fig_h, 1 - x0, (top - legend_h) / fig_h])
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    line_h = 1.0 / max(total_lines, 1)
    y = 1.0
    for lines, color in wrapped:
        block = line_h * (len(lines) + 0.6)
        y -= block
        ax.text(0.01, y + block - line_h * 0.5, "\n".join(lines), fontsize=FONT_SIZE,
                va="top", ha="left", linespacing=1.3,
                bbox=dict(facecolor=color, edgecolor="none", pad=2.8, boxstyle="round,pad=0.25"))

    if omitted:
        ax.text(0.01, 0.0, f"{omitted} supported sentences omitted", fontsize=FONT_SIZE - 1,
                style="italic", color="#555555", va="bottom", ha="left")
    ax_l = fig.add_axes([0, 0, 1, legend_h / fig_h])
    ax_l.axis("off")
    ax_l.legend(handles=[Patch(facecolor=COLOR_OK, label="Supported"),
                         Patch(facecolor=COLOR_WARN, label="Soft warn"),
                         Patch(facecolor=COLOR_FAIL, label="Hard failure"),
                         Patch(facecolor=COLOR_NA, label="Not checkable")],
                loc="center", ncol=4, frameon=False, fontsize=8.5,
                columnspacing=1.0, handlelength=1.1)
    plt.savefig(out, dpi=220)
    plt.close(fig)
    print(f"wrote {out}")


def render_page(frame_img, colored, title, out, text_width_in=4.8, font=6.8,
                frame_max_h_in=2.2):
    """Full-page layout at the text width of the paper (llncs: 4.8 in): frame on
    top, ALL sentences below at a readable size. Include it unscaled, with
    width=\\textwidth, on its own page."""
    global TOTAL_WIDTH_IN, FONT_SIZE
    TOTAL_WIDTH_IN, FONT_SIZE = text_width_in, font
    pad = 0.06
    wrap = max_chars(text_width_in - 2 * pad - 0.1, font)
    line_h = font * 1.38 / 72.0
    wrapped = [(textwrap.wrap(t, wrap) or [t], c) for t, c in colored]
    text_h = sum((len(l) + 0.55) * line_h for l, _ in wrapped)
    ih, iw = frame_img.shape[:2]
    fw = min(text_width_in, frame_max_h_in * iw / ih)
    fh = fw * ih / iw
    title_h, legend_h = 0.26, 0.28
    fig_h = title_h + fh + 0.1 + text_h + 0.08 + legend_h
    fig = plt.figure(figsize=(text_width_in, fig_h))
    ax_t = fig.add_axes([0, 1 - title_h / fig_h, 1, title_h / fig_h]); ax_t.axis("off")
    ax_t.text(0.0, 0.5, title, fontsize=10, fontweight="bold", va="center")
    ax_i = fig.add_axes([0, 1 - (title_h + fh) / fig_h, fw / text_width_in, fh / fig_h])
    ax_i.imshow(frame_img); ax_i.axis("off")
    top_text = 1 - (title_h + fh + 0.1) / fig_h
    ax = fig.add_axes([0, legend_h / fig_h + 0.0, 1, top_text - legend_h / fig_h]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    unit = 1.0 / (text_h / line_h)
    y = 1.0
    for lines, color in wrapped:
        block = unit * (len(lines) + 0.55)
        y -= block
        ax.text(0.008, y + block - unit * 0.27, "\n".join(lines), fontsize=font, va="top",
                ha="left", linespacing=1.25,
                bbox=dict(facecolor=color, edgecolor="none", pad=1.8, boxstyle="round,pad=0.2"))
    ax_l = fig.add_axes([0, 0, 1, legend_h / fig_h]); ax_l.axis("off")
    ax_l.legend(handles=[Patch(facecolor=COLOR_OK, label="Supported"),
                         Patch(facecolor=COLOR_WARN, label="Soft warn"),
                         Patch(facecolor=COLOR_FAIL, label="Hard failure"),
                         Patch(facecolor=COLOR_NA, label="Not checkable")],
                loc="center", ncol=4, frameon=False, fontsize=7, columnspacing=1.0, handlelength=1.1)
    plt.savefig(out, dpi=300); plt.close(fig)
    print(f"wrote {out} ({text_width_in:.1f} in x {fig_h:.2f} in; include with width=\\textwidth)")
    return fig_h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("label", choices=["A", "B"])
    p.add_argument("--frame-sec", type=float, default=None)
    p.add_argument("--frame-idx", type=int, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--wide", action="store_true",
                   help="landscape composite (11 in wide) instead of the 5.1 in strip")
    p.add_argument("--page", action="store_true",
                   help="full page at the paper's text width: frame on top, ALL sentences below, readable unscaled")
    p.add_argument("--flagged-only", action="store_true",
                   help="show only sentences that are not green (larger text, shorter figure)")
    a = p.parse_args()
    out = a.out or f"fig_casestudy_{a.label}.png"

    print(f"detection frame for {a.video}...")
    if a.frame_sec is not None or a.frame_idx is not None:
        img = frame_at(a.video, a.frame_sec, a.frame_idx)
    else:
        img = auto_frame(a.video)
    print("verifying the saved report...")
    colored = colored_sentences(a.video, a.label)
    n = {c: sum(1 for _, k in colored if k == c) for c in (COLOR_OK, COLOR_WARN, COLOR_FAIL, COLOR_NA)}
    print(f"sentences: {len(colored)} total -- {n[COLOR_OK]} supported, {n[COLOR_WARN]} warn, "
          f"{n[COLOR_FAIL]} hard-fail, {n[COLOR_NA]} not-checkable")
    if a.page:
        render_page(img, colored, TITLES[a.label], out)
    elif a.flagged_only:
        kept = [(t, c) for t, c in colored if c != COLOR_OK]
        render_composite(img, kept, TITLES[a.label], out, "flagged", omitted=len(colored) - len(kept))
    else:
        render_composite(img, colored, TITLES[a.label], out, "wide" if a.wide else "narrow")


if __name__ == "__main__":
    main()