"""
RELEASE HEADER
Purpose : Turn the FathomNet manifest into the curated YOLO dataset used to
          train the detector: NOAA camera-trap frames only, reef-fish
          vocabulary, class cuts, per-class cap, and a train/val split in
          which one camera deployment never appears in both splits.
Inputs  : fathomnet_reef/manifest.json (from fathomnet_pull.py)
Outputs : fathomnet_reef/labels/{train,val}/*.txt, data.yaml,
          {train,val}_urls.json, backoff.json
Run     : python curate_fixed.py            (audit only, writes nothing)
          python curate_fixed.py --write
Paper   : Methods, dataset construction; class list and split sizes.
------------------------------------------------------------------------
Curate fathomnet_reef/manifest.json -> YOLO dataset.

Stages:
  1. Restrict to NOAA NMFS camera-trap frames (gfisher) with reef-assemblage
     labels. Source filter is exact; CLUSTER1 removes colloquial-vocabulary
     concepts contributed by other institutions.
  2. Drop classes below MIN_BOXES; route family/genus uncertainty labels
     into the taxonomic backoff hierarchy instead of the class list.
  3. Cap over-represented classes; drop frames left with no boxes.
  4. Stratified group-aware train/val split (one deployment never spans both).
  5. Write YOLO labels, data.yaml, backoff.json.

Usage:
    python curate_fixed.py                 # audit only, writes nothing
    python curate_fixed.py --write
    python curate_fixed.py --write --cap 10000 --min-boxes 3000
"""
import argparse, json, os, random, re
from collections import Counter, defaultdict

OUT = "fathomnet_reef"
SEED = 1337
MIN_VAL_BOXES = 100
SOURCE = "gfisher"   # NOAA NMFS camera-trap deployments, SE US shelf

CLUSTER1 = {
    "Actiniaria", "Anomura", "Anthiadidae", "Asteroidea", "Balistes capriscus",
    "Calamus leucosteus", "Calamus nodosus", "Caranx crysos",
    "Centropristis philadelphica", "Chaetodon ocellatus", "Chaetodon sedentarius",
    "Chromis", "Epinephelus morio", "Haemulon aurolineatum", "Halichoeres",
    "Halichoeres bivittatus", "Holacanthus bermudensis",
    "Hyporthodus flavolimbatus", "Lachnolaimus maximus", "Lutjanus campechanus",
    "Lutjanus griseus", "Lutjanus synagris", "Malacanthus plumieri",
    "Mycteroperca microlepis", "Mycteroperca phenax", "Ophiuroidea",
    "Opistognathus", "Pagrus pagrus", "Pomacentridae", "Porifera",
    "Priacanthus arenatus", "Pristigenys alta", "Pristipomoides",
    "Prognathodes aya", "Pronotogrammus martinicensis", "Ptereleotris",
    "Pterois", "Rhomboplites aurorubens", "Sabellidae", "Selene vomer",
    "Seriola dumerili", "Seriola rivoliana", "Serranus annularis",
    "Serranus phoebe", "Serranus subligarius", "Stenotomus caprinus",
}

# Higher-rank labels functioning as annotator-uncertainty markers for a species
# also in the class list. Never detector classes; they become parent nodes for
# confidence-aware taxonomic backoff.
BACKOFF_PARENTS = {
    "Anthiadidae":   ["Pronotogrammus martinicensis"],
    "Pomacentridae": ["Chromis"],
    "Sabellidae":    [],
    "Asteroidea":    [],
    "Porifera":      [],
    "Ophiuroidea":   [],
    "Actiniaria":    [],
}

# Genus/species pair kept deliberately -- a live two-level backoff case.
KEEP_BOTH = {("Halichoeres", "Halichoeres bivittatus")}

# Classes confirmed to exist in too few deployments for BOTH train and val
# to be non-empty under deployment-level splitting -- train-protection
# necessarily claims their only viable deployment(s), leaving nothing for
# val. Excluded pre-emptively rather than shipped with 0 val boxes.
STRUCTURAL_EXCLUDE = {"Selene vomer"}


# Deployment id of a frame: frames of one deployment must share a split.
def group_key(m):
    """Deployment identifier. Frames sharing it are near-duplicates and must
    never span the train/val boundary.

    NOAA gfisher paths look like  .../gfisher/761901329_cam4_5/<frame>.png
    where 761901329 is the deployment; cam<N> and the trailing segment index
    are the same drop. Both are collapsed to the deployment ID.
    """
    url = m.get("url") or ""
    mt = re.search(r"/(\d{6,})_cam\d+", url)
    if mt:
        return "gfisher:" + mt.group(1)
    mt = re.search(r"/B?([A-Za-z]+\d*)-camera\d+_(\d{2}-\d{2}-\d{2})_(\d{2}-\d{2})", url)
    if mt:
        return mt.group(1) + ":" + mt.group(2) + ":" + mt.group(3)
    return url.rsplit("/", 1)[0] or m["uuid"]


def main(write, cap, min_boxes, val_frac):
    man = json.load(open(f"{OUT}/manifest.json"))

    # --- stage 1: source + vocabulary restriction ---------------------------
    man = [m for m in man if SOURCE in (m.get("url") or "")]
    print(f"{SOURCE} frames: {len(man)}")
    for m in man:
        m["boxes"] = [b for b in m["boxes"] if b["c"] in CLUSTER1]
    man = [m for m in man if m["boxes"]]
    print(f"after vocabulary filter: {len(man)}")

    # FIX: counts must be computed AFTER the source filter, or class-cut
    # thresholds are applied to boxes that are no longer in the dataset.
    counts = Counter(b["c"] for m in man for b in m["boxes"])

    # --- stage 2: class cuts + backoff extraction ---------------------------
    parents = set(BACKOFF_PARENTS)
    keep = {c for c, v in counts.items() if v >= min_boxes and c not in parents
            and c not in STRUCTURAL_EXCLUDE}
    for g, _ in KEEP_BOTH:
        if counts.get(g, 0) >= min_boxes:
            keep.add(g)
    dropped = sorted(set(counts) - keep)
    print(f"\nclasses kept: {len(keep)}   dropped: {len(dropped)}")
    for c in dropped:
        tag = "backoff-parent" if c in parents else "below-threshold"
        print(f"  - {counts[c]:6d}  {c:32s} [{tag}]")

    for m in man:
        m["boxes"] = [b for b in m["boxes"] if b["c"] in keep]
    man = [m for m in man if m["boxes"]]

    # --- stage 3: per-class cap ---------------------------------------------
    # A frame is dropped only if EVERY class in it is over cap, so capping a
    # dominant species does not delete co-occurring rare ones.
    random.Random(SEED).shuffle(man)
    seen, kept_frames = Counter(), []
    for m in man:
        cs = Counter(b["c"] for b in m["boxes"])
        if any(seen[c] < cap for c in cs):
            kept_frames.append(m)
            seen.update(cs)
    man = kept_frames
    print(f"\nafter cap={cap}: {len(man)} frames, {sum(seen.values())} boxes")

    # --- stage 4: stratified group-aware split ------------------------------
    groups = defaultdict(list)
    for m in man:
        groups[group_key(m)].append(m)
    gk = sorted(groups)
    print(f"groups (deployments): {len(gk)}")

    gcount = {g: Counter(b["c"] for m in ms for b in m["boxes"])
              for g, ms in groups.items()}
    total = Counter(b["c"] for m in man for b in m["boxes"])
    need = {c: max(MIN_VAL_BOXES, int(total[c] * val_frac)) for c in keep}
    budget = val_frac * len(man) * 1.5

    # FIX (train-starvation bug): a class whose only deployments get claimed
    # by an even-rarer co-occurring class's val requirement can end up with
    # ZERO train instances -- val coverage was protected, train never was.
    # Reserve each class's smallest deployment as train-only BEFORE running
    # val allocation, so every class is guaranteed >=1 protected deployment.
    protected = set()
    for c in sorted(keep, key=lambda c: total[c]):
        owns_protected = any(gcount[g][c] > 0 for g in protected)
        if owns_protected:
            continue
        c_groups = sorted((g for g in gk if gcount[g][c] > 0),
                           key=lambda g: sum(gcount[g].values()))
        if c_groups:
            protected.add(c_groups[0])
    print(f"train-protected deployments (guarantee every class has train "
          f"data): {len(protected)}")

    # Fixed seed: the split is reproducible from the same manifest.
    rng = random.Random(SEED)
    val_groups, have, n_val = set(), Counter(), 0
    # Rarest class first: its deployments are scarcest, so claim them before
    # the frame budget is spent on abundant species.
    for c in sorted(keep, key=lambda c: total[c]):
        cand = [g for g in gk if g not in val_groups and g not in protected
                and gcount[g][c] > 0]
        rng.shuffle(cand)
        # Smallest deployments first -- buys val coverage at least cost to train.
        cand.sort(key=lambda g: sum(gcount[g].values()))
        for g in cand:
            if have[c] >= need[c]:
                break
            # A class that has not yet reached its floor may exceed the
            # frame budget. Without this, mid-abundance classes processed
            # late get zero val coverage.
            if n_val >= budget and have[c] >= MIN_VAL_BOXES:
                break
            val_groups.add(g)
            have.update(gcount[g])
            n_val += len(groups[g])

    val = [m for g in val_groups for m in groups[g]]
    vset = {m["uuid"] for m in val}
    train = [m for m in man if m["uuid"] not in vset]
    print(f"train {len(train)}  val {len(val)}  ({len(val)/len(man):.1%}) "
          f"from {len(val_groups)}/{len(gk)} groups")

    vc = Counter(b["c"] for m in val for b in m["boxes"])
    thin = [c for c in sorted(keep) if vc[c] < 50]
    if thin:
        print(f"\n!! {len(thin)} classes with <50 val boxes (AP unreliable):")
        for c in thin:
            print(f"     {vc[c]:5d}  {c}")
    else:
        print("\nall classes have >=50 val boxes")

    # Hard check for the bug that shipped previously -- a class can be
    # entirely absent from train despite passing the val-coverage check.
    tc = Counter(b["c"] for m in train for b in m["boxes"])
    zero_train = [c for c in sorted(keep) if tc[c] == 0]
    if zero_train:
        print(f"\n!! {len(zero_train)} classes with ZERO train boxes -- "
              f"model cannot learn these at all:")
        for c in zero_train:
            print(f"     {c}")
        print("    train-protection should prevent this -- investigate "
              "before writing if it still occurs")
    else:
        print("all classes have >0 train boxes")

    if not write:
        print("\n(audit only -- rerun with --write)")
        return

    # --- stage 5: emit ------------------------------------------------------
    classes = sorted(keep)
    cidx = {c: i for i, c in enumerate(classes)}
    for split, items in (("train", train), ("val", val)):
        ld = f"{OUT}/labels/{split}"
        # Wipe before writing -- previous --write runs (different split
        # boundaries as bugs got fixed) left stale label files behind that
        # were never cleaned up. A partial/incremental write here silently
        # accumulates orphans from old splits. Always start clean.
        if os.path.exists(ld):
            import shutil as _shutil
            _shutil.rmtree(ld)
        os.makedirs(ld, exist_ok=True)
        os.makedirs(f"{OUT}/images/{split}", exist_ok=True)
        print(f"writing {len(items)} label files for {split}...")
        for i, m in enumerate(items):
            if i and i % 10000 == 0:
                print(f"  {split}: {i}/{len(items)}")
            W, H = m["width"], m["height"]
            with open(f"{OUT}/labels/{split}/{m['uuid']}.txt", "w") as f:
                for b in m["boxes"]:
                    f.write(f"{cidx[b['c']]} {(b['x']+b['w']/2)/W:.6f} "
                            f"{(b['y']+b['h']/2)/H:.6f} "
                            f"{b['w']/W:.6f} {b['h']/H:.6f}\n")
        json.dump([{"uuid": m["uuid"], "url": m["url"]} for m in items],
                  open(f"{OUT}/{split}_urls.json", "w"))
        print(f"  {split}: done")

    with open(f"{OUT}/data.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(OUT)}\ntrain: images/train\nval: images/val\n")
        f.write(f"nc: {len(classes)}\nnames:\n")
        for i, c in enumerate(classes):
            f.write(f"  {i}: {c}\n")

    json.dump({"parents": BACKOFF_PARENTS,
               "val_groups": sorted(val_groups),
               "note": "populate species->genus->family->order from WoRMS; "
                       "parents listed here are observed uncertainty labels"},
              open(f"{OUT}/backoff.json", "w"), indent=1)
    print(f"\nwrote data.yaml ({len(classes)} classes), labels, "
          f"{{train,val}}_urls.json, backoff.json")
    print("next: python fetch_images.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--cap", type=int, default=10000)
    p.add_argument("--min-boxes", type=int, default=3000)
    p.add_argument("--val-frac", type=float, default=0.15)
    a = p.parse_args()
    main(a.write, a.cap, a.min_boxes, a.val_frac)