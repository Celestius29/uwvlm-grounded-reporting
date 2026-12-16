"""
RELEASE HEADER
Purpose : Download the images of the curated split listed in
          fathomnet_reef/{train,val}_urls.json. Resumable.
Inputs  : fathomnet_reef/{train,val}_urls.json, labels/
Outputs : fathomnet_reef/images/{train,val}/*.jpg
Run     : python fetch_images.py
Paper   : Methods, dataset (needed to retrain the detector).
------------------------------------------------------------------------
Resumable image fetcher. Run after curate.py --write.

Only downloads frames that survived curation. Safe to Ctrl-C and rerun.
Prunes label files whose image failed permanently, so YOLO never sees a
label without a matching image.
"""
import argparse, json, os, urllib.request
from concurrent.futures import ThreadPoolExecutor

OUT = "fathomnet_reef"
UA = {"User-Agent": "Mozilla/5.0 (research dataset fetch)"}


def fetch_split(split, workers, retries):
    items = json.load(open(f"{OUT}/{split}_urls.json"))
    d = f"{OUT}/images/{split}"
    os.makedirs(d, exist_ok=True)

    def get(m):
        p = f"{d}/{m['uuid']}.jpg"
        # Already downloaded (files under 1 KB are treated as failed downloads).
        if os.path.exists(p) and os.path.getsize(p) > 1024:
            return 1
        for _ in range(retries):
            try:
                req = urllib.request.Request(m["url"], headers=UA)
                with urllib.request.urlopen(req, timeout=30) as r, open(p, "wb") as f:
                    f.write(r.read())
                if os.path.getsize(p) > 1024:
                    return 1
            except Exception:
                continue
        # Give up on this image: delete the partial file (its label is pruned later).
        if os.path.exists(p):
            os.remove(p)
        return 0

    with ThreadPoolExecutor(workers) as ex:
        ok = sum(ex.map(get, items))
    print(f"{split}: {ok}/{len(items)} images")

    # Drop orphan labels so mAP is not computed against missing images.
    ld, n = f"{OUT}/labels/{split}", 0
    for fn in os.listdir(ld):
        if not os.path.exists(f"{d}/{fn[:-4]}.jpg"):
            os.remove(f"{ld}/{fn}")
            n += 1
    if n:
        print(f"  pruned {n} orphan labels")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--retries", type=int, default=3)
    a = p.parse_args()
    for s in ("val", "train"):
        fetch_split(s, a.workers, a.retries)
