"""
RELEASE HEADER
Purpose : Per-class instance counts, train vs validation, from the YOLO label files.
Inputs  : fathomnet_reef/data.yaml, fathomnet_reef/labels/{train,val}
Outputs : fig_dataset.png (and a printed table)
Run     : python make_fig_dataset.py
Paper   : Dataset figure (class distribution).
------------------------------------------------------------------------
Per-class instance counts, train vs validation, from the YOLO label files
of the curated dataset. Reads names from data.yaml; counts one instance
per line of each label file. Writes fig_dataset.png and prints the table.

Usage: python make_fig_dataset.py
"""
import glob, os
from collections import Counter
import yaml
import matplotlib.pyplot as plt

ROOT = "fathomnet_reef"
cfg = yaml.safe_load(open(os.path.join(ROOT, "data.yaml")))
names = cfg["names"]
if isinstance(names, list):
    names = {i: n for i, n in enumerate(names)}

# One instance per line of each YOLO label file; first field is the class id.
def count(split):
    c = Counter()
    for f in glob.glob(os.path.join(ROOT, "labels", split, "*.txt")):
        for line in open(f):
            parts = line.split()
            if parts:
                c[int(parts[0])] += 1
    return c

tr, va = count("train"), count("val")
order = sorted(names, key=lambda k: -(tr[k] + va[k]))

print(f"{'class':32s} {'train':>8s} {'val':>8s}")
for k in order:
    print(f"{names[k]:32s} {tr[k]:8d} {va[k]:8d}")
print(f"{'TOTAL':32s} {sum(tr.values()):8d} {sum(va.values()):8d}")

fig, ax = plt.subplots(figsize=(5.1, 0.17 * len(order) + 1.0))
y = range(len(order))
ax.barh([i + 0.2 for i in y], [tr[k] for k in order], height=0.4,
        label="train", color="#4c72b0")
ax.barh([i - 0.2 for i in y], [va[k] for k in order], height=0.4,
        label="val", color="#dd8452")
ax.set_yticks(list(y))
ax.set_yticklabels([names[k] for k in order], fontsize=6, style="italic")
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlabel("annotated instances (log scale)", fontsize=8)
ax.tick_params(axis="x", labelsize=7)
ax.legend(fontsize=7, frameon=False)
plt.tight_layout()
plt.savefig("fig_dataset.png", dpi=220)
print("wrote fig_dataset.png")
