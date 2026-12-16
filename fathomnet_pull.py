"""
RELEASE HEADER
Purpose : Query FathomNet for bounding-box counts per concept ("audit") and
          resolve every image + box of the chosen concepts into a manifest
          ("manifest"). First step of building the detector dataset.
Inputs  : FathomNet API (internet).
Outputs : concept_counts.json, fathomnet_reef/manifest.json, fathomnet_reef/classes.json
Run     : python fathomnet_pull.py audit
          python fathomnet_pull.py manifest --min-boxes 3000
Paper   : Methods, dataset construction. (The 'download' stage is superseded by
          curate_fixed.py + fetch_images.py, which make the group-aware split.)
------------------------------------------------------------------------
FathomNet -> YOLO dataset builder for reef-fish habitat survey.

Stage 1: audit    -- concept counts, pick class list, no downloads
Stage 2: manifest -- resolve images+boxes for chosen classes
Stage 3: download -- fetch images, write YOLO labels + data.yaml

Usage:
    python fathomnet_pull.py audit
    python fathomnet_pull.py manifest --min-boxes 3000
    python fathomnet_pull.py download --workers 16
"""
import argparse, json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from fathomnet.api import boundingboxes, images

OUT = "fathomnet_reef"

# Annotator-uncertainty placeholders. Never detector classes.
# Retained separately -- they justify the taxonomic-backoff mechanism.
JUNK = {
    "", "marine organism", "bony fish", "Chordata", "Animalia",
    "physical object", "unknown", "trash", "equipment",
}

# Deep-sea benthic (MBARI) markers -- excluded to keep one coherent habitat.
# Any concept co-occurring mainly with these is dropped at manifest stage.
BENTHIC_MARKERS = {
    "Strongylocentrotus fragilis", "Scotoplanes globosa", "Peniagone",
    "Peniagone sp. A", "Pannychia moseleyi", "Keratoisis", "Munidopsis",
    "Hexactinellida", "Heterochone calyx", "Staurocalyptus", "Sebastolobus",
    "Chionoecetes tanneri", "Rathbunaster californicus", "Paragorgia arborea",
    "Pennatulacea", "Bathochordaeus stygius", "Anoplopoma fimbria",
    "Merluccius productus", "Psolus squamatus", "Abyssocucumis abyssorum",
}


# Count boxes per FathomNet concept once, so classes can be chosen by box count.
def audit():
    rows = boundingboxes.count_total_by_concept()
    counts = sorted(((r.concept, r.count) for r in rows), key=lambda t: -t[1])
    json.dump(counts, open("concept_counts.json", "w"), indent=1)
    print(f"{len(counts)} concepts, {sum(v for _, v in counts):,} boxes")
    for t in (10000, 5000, 3000, 2000, 1000, 500, 200):
        print(f"  >={t:6d}: {sum(1 for _, v in counts if v >= t):4d} concepts")
    print("\ntop 60 after junk/benthic filter:")
    kept = [(k, v) for k, v in counts if k not in JUNK and k not in BENTHIC_MARKERS]
    for k, v in kept[:60]:
        print(f"  {v:7d}  {k}")


# Concepts with enough boxes, minus junk and benthic (non-fish) concepts.
def pick_classes(min_boxes):
    counts = dict(json.load(open("concept_counts.json")))
    return sorted(
        k for k, v in counts.items()
        if v >= min_boxes and k not in JUNK and k not in BENTHIC_MARKERS
    )


# One record per image with all its boxes, for the candidate classes.
def manifest(min_boxes, benthic_frac=0.25):
    classes = pick_classes(min_boxes)
    print(f"{len(classes)} candidate classes @ >={min_boxes} boxes")

    # Pull image records per concept (each carries all its boxes).
    by_uuid = {}
    for c in classes:
        try:
            recs = images.find_by_concept(c)
        except Exception as e:
            print(f"  !! {c}: {e}", file=sys.stderr)
            continue
        for r in recs:
            by_uuid[r.uuid] = r
        print(f"  {c:38s} {len(recs):6d} images")

    # Drop frames dominated by deep-sea concepts -- keeps habitat coherent.
    keep, dropped = {}, 0
    for uuid, r in by_uuid.items():
        labels = [b.concept for b in (r.boundingBoxes or [])]
        if not labels:
            continue
        if sum(l in BENTHIC_MARKERS for l in labels) / len(labels) > benthic_frac:
            dropped += 1
            continue
        keep[uuid] = r
    print(f"kept {len(keep)} images, dropped {dropped} benthic-dominated")

    # Classes surviving the frame filter, with real post-filter counts.
    post = Counter(
        b.concept for r in keep.values() for b in (r.boundingBoxes or [])
        if b.concept in set(classes)
    )
    final = sorted(k for k, v in post.items() if v >= min_boxes)
    print(f"{len(final)} classes survive frame filtering")
    for k in final:
        print(f"  {post[k]:7d}  {k}")

    os.makedirs(OUT, exist_ok=True)
    json.dump(final, open(f"{OUT}/classes.json", "w"), indent=1)
    json.dump(
        [{"uuid": u, "url": r.url, "width": r.width, "height": r.height,
          "boxes": [{"c": b.concept, "x": b.x, "y": b.y, "w": b.width, "h": b.height}
                    for b in (r.boundingBoxes or []) if b.concept in set(final)]}
         for u, r in keep.items()],
        open(f"{OUT}/manifest.json", "w"))
    print(f"wrote {OUT}/manifest.json")


# Legacy downloader with a random (not group-aware) split; not used for the paper.
def download(workers=16, val_frac=0.15):
    import urllib.request
    classes = json.load(open(f"{OUT}/classes.json"))
    cidx = {c: i for i, c in enumerate(classes)}
    man = json.load(open(f"{OUT}/manifest.json"))
    man = [m for m in man if m["boxes"]]

    # Split by image, not by box. Group-aware splitting by deployment would be
    # better -- FathomNet frames from one dive are near-duplicates and will
    # leak between train/val. See note below.
    n_val = int(len(man) * val_frac)
    splits = {"val": man[:n_val], "train": man[n_val:]}

    for split, items in splits.items():
        os.makedirs(f"{OUT}/images/{split}", exist_ok=True)
        os.makedirs(f"{OUT}/labels/{split}", exist_ok=True)

        def fetch(m):
            ip = f"{OUT}/images/{split}/{m['uuid']}.jpg"
            if not os.path.exists(ip):
                try:
                    urllib.request.urlretrieve(m["url"], ip)
                except Exception:
                    return 0
            W, H = m["width"], m["height"]
            with open(f"{OUT}/labels/{split}/{m['uuid']}.txt", "w") as f:
                for b in m["boxes"]:
                    xc = (b["x"] + b["w"] / 2) / W
                    yc = (b["y"] + b["h"] / 2) / H
                    f.write(f"{cidx[b['c']]} {xc:.6f} {yc:.6f} "
                            f"{b['w']/W:.6f} {b['h']/H:.6f}\n")
            return 1

        with ThreadPoolExecutor(workers) as ex:
            ok = sum(ex.map(fetch, items))
        print(f"{split}: {ok}/{len(items)}")

    with open(f"{OUT}/data.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(OUT)}\ntrain: images/train\nval: images/val\n")
        f.write(f"nc: {len(classes)}\nnames:\n")
        for i, c in enumerate(classes):
            f.write(f"  {i}: {c}\n")
    print(f"wrote {OUT}/data.yaml")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["audit", "manifest", "download"])
    p.add_argument("--min-boxes", type=int, default=3000)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    {"audit": lambda: audit(),
     "manifest": lambda: manifest(a.min_boxes),
     "download": lambda: download(a.workers)}[a.stage]()
