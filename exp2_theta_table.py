"""
RELEASE HEADER
Purpose : Experiment 2, choice of thresholds: species- vs family-level entries
          per clip for theta 0.40-0.65 (from the stored 0.55 record and the WoRMS
          map, no detector), the theta_low / theta_high rule, and whether each
          record could be rebuilt without the detector.
Inputs  : pipeline_results_models.json, fathomnet_reef/worms_taxonomy.json
Outputs : printed table and choice
Run     : python exp2_theta_table.py
Paper   : Backoff-threshold experiment (choice of 0.50 and 0.60).
------------------------------------------------------------------------
Experiment 2, step 1 (no detector, no language model).

For each theta, how many species-level and family-level (backed-off) entries
each clip's evidence record would have. Uses only the stored theta=0.55
evidence record (identical in all 120 existing runs per clip) and the WoRMS
family map that evidence_bridge.run_survey() uses:

  * a detector class's mean confidence is known exactly for species-level
    entries (conf_mean) and to 2 decimals for backed-off classes
    (backoff_reason "...conf_mean=0.52 < thr=0.55");
  * at threshold theta a class backs off to its WoRMS family iff
    mean_conf < theta, and backed-off classes of the same family are pooled
    into one entry (same rule as run_survey()).

It also says whether the full evidence record at theta can be rebuilt WITHOUT
the detector: only if every entry that changes has exactly one detector class
before and after (then all its numbers are that class's numbers). Pooling or
splitting a multi-class entry needs per-frame / per-track data, which is not
stored anywhere.

Usage: python exp2_theta_table.py [--thetas 0.40 0.45 ...]
"""
import argparse, json, re

THETAS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
WORMS_MAP = "fathomnet_reef/worms_taxonomy.json"
VIDEOS = ["pilot_clip.mp4", "clip3_fwc.mp4"]


def stored_evidence():
    runs = json.load(open("pipeline_results_models.json"))
    out = {}
    for v in VIDEOS:
        evs = {json.dumps(r["evidence"], sort_keys=True) for r in runs if r["video"] == v}
        assert len(evs) == 1, f"{v}: stored evidence differs between runs"
        out[v] = json.loads(evs.pop())
    return out


def classes(ev):
    """detector class -> (mean conf, entry it belongs to at 0.55, n classes in that entry)"""
    cls = {}
    for s in ev["species"]:
        if s["backed_off_from"]:
            members = [s["backed_off_from"]] + list(s.get("other_candidates") or [])
            confs = dict((m, float(c)) for m, c in
                         re.findall(r"([A-Z][a-z]+ [a-z]+): conf_mean=([0-9.]+)", s["backoff_reason"]))
            if len(members) == 1:
                confs = {members[0]: float(re.search(r"conf_mean=([0-9.]+)", s["backoff_reason"])[1])}
            for m in members:
                cls[m] = (confs[m], s["taxon"], len(members))
        else:
            cls[s["taxon"]] = (s["conf_mean"], s["taxon"], 1)
    return cls


# Group classes as run_survey would at this theta (backed-off classes pooled per family).
def entries_at(cls, fam, theta):
    """reported taxon -> list of member classes, as run_survey() groups them."""
    groups = {}
    for name, (conf, _, _) in cls.items():
        rep = fam.get(name) if conf < theta and fam.get(name) and fam.get(name) != name else name
        groups.setdefault(rep, []).append(name)
    return groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--thetas", nargs="+", type=float, default=THETAS)
    a = p.parse_args()
    tax = json.load(open(WORMS_MAP)).get("taxonomy", {})
    fam = {n: r.get("family") for n, r in tax.items() if r.get("family")}
    evs = stored_evidence()

    table = {}
    for v in VIDEOS:
        cls = classes(evs[v])
        base = entries_at(cls, fam, 0.55)
        print(f"\n{v}: {len(cls)} detector classes")
        for n, (c, e, k) in sorted(cls.items(), key=lambda x: x[1][0]):
            print(f"   {n:26s} mean conf {c:.4f}   family {fam.get(n, '?'):16s} at 0.55 -> {e}")
        print(f"\n   {'theta':>5s} {'entries':>8s} {'species':>8s} {'family':>7s} {'backed-off classes':>19s}   rebuildable without detector")
        for th in a.thetas:
            g = entries_at(cls, fam, th)
            n_fam = sum(1 for t, m in g.items() if t not in cls)
            n_bo = sum(len(m) for t, m in g.items() if t not in cls)
            changed = [t for t in set(g) | set(base) if sorted(g.get(t, [])) != sorted(base.get(t, []))]
            multi = [t for t in changed if len(g.get(t, [])) > 1 or len(base.get(t, [])) > 1]
            rebuild = "yes (theta = stored)" if th == 0.55 else (
                "yes (every changed entry has 1 class)" if not multi
                else "NO: " + ", ".join(sorted(multi)) + " need per-class tracks/frames")
            print(f"   {th:5.2f} {len(g):8d} {len(g) - n_fam:8d} {n_fam:7d} {n_bo:19d}   {rebuild}")
            table[(v, th)] = dict(entries=len(g), species=len(g) - n_fam, family=n_fam,
                                  backed_off_classes=n_bo, rebuild=not multi, groups=g)

    # First theta (in search order) that changes the count on both clips, else on one clip.
    def pick(cands, key):
        both = [t for t in cands if all(table[(v, t)][key] != table[(v, 0.55)][key] for v in VIDEOS)]
        one = [t for t in cands if any(table[(v, t)][key] != table[(v, 0.55)][key] for v in VIDEOS)]
        return (both[0], "both clips") if both else ((one[0], "ONE clip only") if one else (None, "none"))

    for key in ("family", "backed_off_classes"):
        lo = pick(sorted([t for t in a.thetas if t < 0.55], reverse=True), key)
        hi = pick(sorted([t for t in a.thetas if t > 0.55]), key)
        print(f"\nchoice by '{key}' count: theta_low = {lo[0]} (changes {lo[1]}), "
              f"theta_high = {hi[0]} (changes {hi[1]})")

    for th in (0.50, 0.60):
        print(f"\nevidence changes at theta {th:.2f} vs 0.55:")
        for v in VIDEOS:
            g, base = table[(v, th)]["groups"], table[(v, 0.55)]["groups"]
            for t in sorted(set(base) - set(g)):
                print(f"   {v}: - {t} [{base[t]}]")
            for t in sorted(set(g) - set(base)):
                print(f"   {v}: + {t} [{g[t]}]")
            for t in sorted(set(g) & set(base)):
                if sorted(g[t]) != sorted(base[t]):
                    print(f"   {v}: ~ {t}: members {base[t]} -> {g[t]}")


if __name__ == "__main__":
    main()
