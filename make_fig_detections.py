"""
RELEASE HEADER
Purpose : 4-panel figure of detector output on validation frames with several
          species, with a legend coloured like Ultralytics' boxes.
Inputs  : fathomnet_reef/{images,labels}/val, detector weights
Outputs : fig_detections_4panel.png
Run     : python make_fig_detections.py
Paper   : Detection examples figure.
------------------------------------------------------------------------
Auto-select 4 validation frames with multiple distinct species, run
detection, and build a 4-panel figure with a color-coded species count
legend in the band between the two rows. Legend swatch colors are pulled
directly from Ultralytics' own per-class palette, so they exactly match
the box colors drawn on the frames.

Usage: python make_fig_detections.py
"""
import glob, os, random
from collections import Counter
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from ultralytics import YOLO
from ultralytics.utils.plotting import colors as ul_colors

LABELS_DIR = "fathomnet_reef/labels/val"
IMAGES_DIR = "fathomnet_reef/images/val"
WEIGHTS = "runs/detect/runs_ablation/yolo26s/weights/best.pt"
N_PANELS = 4
MIN_CLASSES = 2
MIN_BOXES = 2
CONF = 0.35

# Fixed seed: the same 4 frames are chosen every run.
random.seed(0)

candidates = []
for lf in glob.glob(f"{LABELS_DIR}/*.txt"):
    lines = [l.split() for l in open(lf) if l.strip()]
    if not lines:
        continue
    classes = set(int(p[0]) for p in lines)
    n_boxes = len(lines)
    if len(classes) >= MIN_CLASSES and n_boxes >= MIN_BOXES:
        uuid = os.path.basename(lf)[:-4]
        img = f"{IMAGES_DIR}/{uuid}.jpg"
        if os.path.exists(img):
            candidates.append((img, len(classes), n_boxes))

print(f"found {len(candidates)} candidate frames")
# Prefer frames with many species and boxes; sample 4 from the top 30.
candidates.sort(key=lambda c: (-c[1], -c[2]))
top = candidates[:30]
random.shuffle(top)
chosen = [c[0] for c in top[:N_PANELS]]
print("selected frames:")
for c in chosen:
    print(f"  {c}")

model = YOLO(WEIGHTS)
names = model.names

results = [model.predict(f, conf=CONF, imgsz=1280, verbose=False)[0] for f in chosen]

class_counts = Counter()
for r in results:
    if r.boxes is not None:
        for c in r.boxes.cls.tolist():
            class_counts[int(c)] += 1

legend_classes = sorted(class_counts, key=lambda c: -class_counts[c])

fig = plt.figure(figsize=(11, 9.5))
gs = gridspec.GridSpec(3, 2, height_ratios=[1, 0.28, 1], hspace=0.08, wspace=0.03,
                        figure=fig)

img_axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])]

for ax, r in zip(img_axes, results):
    img = cv2.cvtColor(r.plot(line_width=2, font_size=11), cv2.COLOR_BGR2RGB)
    ax.imshow(img)
    ax.axis("off")

leg_ax = fig.add_subplot(gs[1, :])
leg_ax.axis("off")

patches = []
for cid in legend_classes:
    # Legend colours from Ultralytics' own palette, matching the drawn boxes.
    rgb = tuple(v / 255 for v in ul_colors(cid, bgr=False))
    label = f"{names[cid]} ({class_counts[cid]})"
    patches.append(Patch(facecolor=rgb, edgecolor="black", linewidth=0.5, label=label))

ncol = 4 if len(patches) > 6 else max(1, len(patches))
leg_ax.legend(handles=patches, loc="center", ncol=ncol, frameon=False,
              fontsize=10, handlelength=1.2, handleheight=1.2,
              columnspacing=1.2, labelspacing=0.6)

out = "fig_detections_4panel.png"
plt.savefig(out, dpi=200, bbox_inches="tight")
print(f"\nwrote {out}")
print(f"legend species (by count): "
      f"{[(names[c], class_counts[c]) for c in legend_classes]}")