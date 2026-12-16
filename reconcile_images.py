"""
RELEASE HEADER
Purpose : Make images/{train,val} agree with the final {train,val}_urls.json:
          move misplaced images, fetch missing ones, report orphans. Only
          needed if curate_fixed.py --write was re-run after images were fetched.
Inputs  : fathomnet_reef/{train,val}_urls.json, images/
Outputs : corrected fathomnet_reef/images/{train,val}
Run     : python reconcile_images.py
Paper   : Methods, dataset (housekeeping for retraining).
------------------------------------------------------------------------
Reconcile images/{train,val} against the CURRENT train_urls.json /
val_urls.json (the source of truth after the final curate_fixed.py --write).

Images were only fetched once, against whichever split existed at fetch
time. Since the split boundary shifted across multiple curate_fixed.py
--write runs (bug fixes changed group assignment), some images now sit in
the wrong split folder relative to the final labels. This script:

  1. Builds the correct UUID -> split mapping from the current urls.json
  2. Moves any image found in the wrong split folder to the correct one
     (fast local move, no re-download)
  3. Fetches any image missing from BOTH folders (should be rare)
  4. Reports (does not delete) orphan images that belong to neither split
     -- e.g. leftover from a dropped class. Harmless, just wasted disk.

Usage: python reconcile_images.py
"""
import json, os, shutil, urllib.request

OUT = "fathomnet_reef"
UA = {"User-Agent": "Mozilla/5.0 (research dataset fetch)"}


# uuid -> (split, url) according to the current split files.
def load_split_map():
    correct = {}
    for split in ("train", "val"):
        items = json.load(open(f"{OUT}/{split}_urls.json"))
        for m in items:
            correct[m["uuid"]] = (split, m["url"])
    return correct


def main():
    correct = load_split_map()
    print(f"{len(correct)} images should exist across train+val per current split")

    on_disk = {}
    for split in ("train", "val"):
        d = f"{OUT}/images/{split}"
        os.makedirs(d, exist_ok=True)
        for fn in os.listdir(d):
            if fn.endswith(".jpg"):
                on_disk[fn[:-4]] = split

    moved, fetched, orphans, already_ok = 0, 0, 0, 0

    for uuid, cur_split in on_disk.items():
        if uuid not in correct:
            orphans += 1  # belongs to a dropped class -- harmless, left alone
            continue
        right_split, _ = correct[uuid]
        if cur_split != right_split:
            src = f"{OUT}/images/{cur_split}/{uuid}.jpg"
            dst = f"{OUT}/images/{right_split}/{uuid}.jpg"
            shutil.move(src, dst)
            moved += 1
        else:
            already_ok += 1

    # Anything in correct[] not found anywhere on disk needs fetching.
    on_disk_after_move = set(on_disk) - {u for u in on_disk if u not in correct}
    for uuid, (split, url) in correct.items():
        dst = f"{OUT}/images/{split}/{uuid}.jpg"
        if os.path.exists(dst):
            continue
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r, open(dst, "wb") as f:
                f.write(r.read())
            fetched += 1
        except Exception as e:
            print(f"  !! failed to fetch {uuid}: {e}")

    print(f"\nalready correct: {already_ok}")
    print(f"moved to correct split: {moved}")
    print(f"freshly fetched (were missing entirely): {fetched}")
    print(f"orphans left in place (belong to dropped classes, harmless): {orphans}")

    tc = len(os.listdir(f"{OUT}/images/train"))
    vc = len(os.listdir(f"{OUT}/images/val"))
    lt = len(os.listdir(f"{OUT}/labels/train"))
    lv = len(os.listdir(f"{OUT}/labels/val"))
    print(f"\nfinal counts -- images/train: {tc}  labels/train: {lt}")
    print(f"                images/val:   {vc}  labels/val:   {lv}")
    if tc < lt or vc < lv:
        print("!! images still short of labels -- something didn't fetch, investigate")
    else:
        print("images >= labels in both splits -- consistent")


if __name__ == "__main__":
    main()
