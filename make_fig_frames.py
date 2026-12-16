"""
RELEASE HEADER
Purpose : Detection frames of both case-study clips side by side.
Inputs  : videos, detector weights
Outputs : fig_frames.png
Run     : python make_fig_frames.py
Paper   : Figure 1.
------------------------------------------------------------------------
Figure 1: detection frames for both case-study clips, side by side, full
page width.

Usage: python make_fig_frames.py
"""
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

WEIGHTS = "runs/detect/runs_ablation/yolo26s/weights/best.pt"
CLIPS = [("pilot_clip.mp4", "Clip A (SEAMAP-SA)"),
         ("clip3_fwc.mp4", "Clip B (FWC FIM)")]
TOTAL_WIDTH_IN = 5.1


def box_overlap_penalty(boxes_xyxy):
    """Sum of pairwise IoU across all boxes in a frame. High values mean
    boxes sit on top of each other, which makes Ultralytics' own label
    text collide and render illegibly -- prefer frames where this is low,
    not just frames with the most raw detections."""
    if len(boxes_xyxy) < 2:
        return 0.0
    total = 0.0
    for i in range(len(boxes_xyxy)):
        x1, y1, x2, y2 = boxes_xyxy[i]
        a1 = max(0, x2 - x1) * max(0, y2 - y1)
        for j in range(i + 1, len(boxes_xyxy)):
            xx1, yy1, xx2, yy2 = boxes_xyxy[j]
            ix1, iy1 = max(x1, xx1), max(y1, yy1)
            ix2, iy2 = min(x2, xx2), min(y2, yy2)
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = iw * ih
            a2 = max(0, xx2 - xx1) * max(0, yy2 - yy1)
            union = a1 + a2 - inter
            if union > 0:
                total += inter / union
    return total


def find_good_detection_frame(video, weights, min_boxes=1, max_scan=900, stride=5):
    """Score candidate frames by (many boxes, little box-on-box overlap),
    not raw box count alone -- a frame with 2 heavily overlapping boxes
    renders with collided, illegible labels even though it "has more
    detections" than a cleaner frame with well-separated boxes."""
    model = YOLO(weights)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    candidates = []
    scanned = 0
    for idx in range(0, min(total, max_scan), stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        scanned += 1
        r = model.predict(frame, conf=0.35, imgsz=1280, verbose=False)[0]
        n = 0 if r.boxes is None else len(r.boxes)
        if n >= min_boxes:
            xyxy = r.boxes.xyxy.tolist() if r.boxes is not None else []
            penalty = box_overlap_penalty(xyxy)
            score = n - 3 * penalty  # reward detections, punish overlap hard
            candidates.append((score, n, penalty, idx, r))
        if len(candidates) >= 15:  # enough candidates to pick a clean one from
            break
    cap.release()
    if not candidates:
        raise RuntimeError(f"scanned {scanned} frames, found no detections in {video}")

    candidates.sort(key=lambda c: -c[0])
    score, n, penalty, idx, r = candidates[0]
    img = cv2.cvtColor(r.plot(line_width=2, font_size=12), cv2.COLOR_BGR2RGB)
    print(f"  {video}: scanned {scanned} frames, selected frame {idx} "
          f"({n} detections, overlap penalty {penalty:.2f})")
    return img


def main():
    imgs = []
    for video, label in CLIPS:
        print(f"scanning {video}...")
        imgs.append((find_good_detection_frame(video, WEIGHTS), label))

    fig, axes = plt.subplots(1, 2, figsize=(TOTAL_WIDTH_IN, TOTAL_WIDTH_IN * 0.38))
    for ax, (img, label) in zip(axes, imgs):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(label, fontsize=9.5, pad=4)

    plt.tight_layout(pad=0.4)
    out = "fig_frames.png"
    plt.savefig(out, dpi=220, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()