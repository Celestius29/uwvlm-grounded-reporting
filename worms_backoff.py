"""
RELEASE HEADER
Purpose : Look up every detector class in WoRMS (order > family > genus >
          species). evidence_bridge.py uses the family to report a
          low-confidence species detection at family level ("backoff").
Inputs  : fathomnet_reef/data.yaml (class list); WoRMS REST API (internet)
Outputs : fathomnet_reef/worms_taxonomy.json
Run     : python worms_backoff.py
Paper   : Methods, confidence-aware taxonomic backoff.
------------------------------------------------------------------------
Build the taxonomic backoff hierarchy for confidence-aware backoff.

For every detector class (species/genus) and every observed backoff-parent
label, resolve the full WoRMS chain (order -> family -> genus -> species).
Output lets the report-structuring layer collapse a low-confidence species
call up to genus/family/order, matching how field biologists actually write
uncertain IDs ("unidentified serranid").

Run this AFTER curate_fixed.py --write, so it reads the real class list from
data.yaml. Falls back to CLUSTER1 + BACKOFF_PARENTS if data.yaml isn't there
yet -- fine for a dry run, but rerun once the dataset is written so the
'in_class_list' flags are accurate.

Usage:
    python worms_backoff.py
"""
import json, re, time, urllib.parse, urllib.request

REST = "https://www.marinespecies.org/rest"

# One extra backoff level below AphiaID's built-in ranks: NOAA/reef-fish
# survey convention uses a handful of family-level "unidentified" buckets
# that don't correspond to a WoRMS colloquial synonym. Left empty; fill in
# if the confusion analysis shows a family collapsing badly.
MANUAL_ALIASES = {}


# Class names from data.yaml (fallback: the CLUSTER1 list in curate_fixed.py).
def load_class_list():
    try:
        lines = open("fathomnet_reef/data.yaml").read().splitlines()
    except FileNotFoundError:
        print("data.yaml not found -- using CLUSTER1 fallback (run curate_fixed.py --write first for the real list)")
        src = open("curate_fixed.py").read()
        m = re.search(r"CLUSTER1 = \{(.*?)\}", src, re.S)
        return re.findall(r'"([^"]+)"', m.group(1))

    in_names, names = False, {}
    for l in lines:
        if l.strip() == "names:":
            in_names = True
            continue
        if in_names:
            m = re.match(r"^\s+(\d+):\s*(.+?)\s*$", l)
            if m:
                names[int(m.group(1))] = m.group(2)
            elif l.strip() and not l.startswith((" ", "\t")):
                break  # left the names: block

    if not names:
        print("data.yaml found but no classes parsed -- check its format")
        src = open("curate_fixed.py").read()
        m = re.search(r"CLUSTER1 = \{(.*?)\}", src, re.S)
        return re.findall(r'"([^"]+)"', m.group(1))

    print(f"loaded {len(names)} classes from data.yaml")
    return [names[i] for i in sorted(names)]


# Best WoRMS match for one name, with retries and back-off on network errors.
def worms_lookup(name, retries=3):
    url = (f"{REST}/AphiaRecordsByMatchNames?"
           f"scientificnames[]={urllib.parse.quote(name)}&marine_only=false")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                data = json.loads(r.read())
            if data and data[0]:
                return data[0][0]
            return None
        except Exception as e:
            if attempt == retries - 1:
                print(f"  !! {name}: {e}")
                return None
            time.sleep(2 * (attempt + 1))


def main():
    names = load_class_list()
    # Genus-only labels (e.g. "Chromis", "Halichoeres") match fine via
    # AphiaRecordsByMatchNames; WoRMS treats them as rank=Genus records.
    all_names = sorted(set(names) | set(MANUAL_ALIASES))

    chain = {}
    misses = []
    for i, name in enumerate(all_names, 1):
        rec = worms_lookup(MANUAL_ALIASES.get(name, name))
        if rec is None:
            misses.append(name)
            continue
        chain[name] = {
            "aphia_id": rec.get("AphiaID"),
            "rank": rec.get("rank"),
            "genus": rec.get("genus"),
            "family": rec.get("family"),
            "order": rec.get("order"),
            "class": rec.get("class"),
            "phylum": rec.get("phylum"),
            "valid_name": rec.get("valid_name"),
        }
        print(f"[{i}/{len(all_names)}] {name:32s} -> "
              f"{rec.get('family')} / {rec.get('order')}")
        time.sleep(0.3)  # be polite to the API

    if misses:
        print(f"\n{len(misses)} unresolved (check spelling / try genus only):")
        for m in misses:
            print(f"  - {m}")

    # Group by family -- these are your predicted confusion clusters and the
    # natural backoff target for a low-confidence species call.
    by_family = {}
    for name, c in chain.items():
        fam = c["family"] or f"(no family -- rank={c['rank']}, class={c['class']})"
        by_family.setdefault(fam, []).append(name)

    print("\nfamily groupings (backoff targets):")
    for fam, members in sorted(by_family.items(), key=lambda kv: -len(kv[1])):
        if len(members) > 1:
            print(f"  {fam:45s} ({len(members)}): {', '.join(sorted(members))}")

    singletons = sorted(m for ms in by_family.values() if len(ms) == 1 for m in ms)
    if singletons:
        print(f"\n{len(singletons)} classes with no family-mate "
              f"(no species-level backoff target, only genus/order):")
        for m in singletons:
            print(f"  - {m}")

    out = {
        "taxonomy": chain,
        "by_family": by_family,
        "unresolved": misses,
        "backoff_order": ["species", "genus", "family", "order"],
    }
    json.dump(out, open("fathomnet_reef/worms_taxonomy.json", "w"), indent=1)
    print(f"\nwrote fathomnet_reef/worms_taxonomy.json "
          f"({len(chain)} resolved, {len(misses)} unresolved)")


if __name__ == "__main__":
    main()