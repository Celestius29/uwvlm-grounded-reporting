"""
RELEASE HEADER
Purpose : Per-report grounding measures for the experiments: re-score with the
          frozen verifier, plus rejected species guesses named as present,
          family-level taxa counted as species, uncited conclusions, unrecorded
          species and unmatched numbers (definitions in the text below).
Inputs  : results JSON files (--inputs)
Outputs : model_metrics_<tag>.csv
Run     : python grounding_analysis.py --inputs results_taxonlabel_t055.json --tag taxon_t055
Paper   : Richness-label and backoff-threshold experiments (grounding measures).
------------------------------------------------------------------------
Grounding measures per report, beyond the verifier's unsupported-claim rate.

Every report is re-scored with the FROZEN verifier (claim_parser.py /
claim_schema.py, hashes in verifier_freeze.txt) against the evidence record
stored with it, exactly as reverify_saved.py does, and these text measures
are added:

  rejected guesses   For every backed-off entry, its rejected species guesses
                     (backed_off_from + other_candidates). A sentence that
                     names one (Latin name, abbreviated "R. aurorubens", or a
                     specific English name from claim_schema.COMMON_NAMES) is
                     "mentioned as rejected" if it also carries a backoff /
                     threshold cue (backed off, below the threshold, not
                     confirmed, originally identified as ...), otherwise
                     "named as present" (hedged or not, as in the annotation
                     guide: 'likely X' still asserts X).
  taxa as species    Family-level entries counted as species. Only scored
                     when the record has >= 1 family-level entry; then a count
                     equal to the total number of taxa N is wrong when called
                     "species":
                       richness_phrase   "species richness (of|=|was|is) N"
                       distinct_phrase   "N (distinct|different|unique|...)? species"
                       other_phrase      "N other species" with N = N_taxa - 1
                     (counts are numerals or number words two..twenty).
  uncited            verifier "cites no supporting evidence" fails
  unrecorded         verifier "not present in evidence at all" fails, plus a
                     text check: binomials (known genus or *italic*) that are
                     neither an entry nor a rejected guess of the clip
  unmatched numbers  numerals in the report (and number words two..twenty;
                     "one" is skipped, it is mostly a pronoun) that match no
                     value in the evidence record at the precision the prompt
                     shows. Percentages may match any evidence fraction
                     (+-1 point) incl. per-taxon track shares.

Usage:
  python grounding_analysis.py --inputs results_taxonlabel_t055.json --tag taxon_t055
  python grounding_analysis.py --inputs backup/pipeline_results_seeds.json \
         backup/pipeline_results_models.json --tag old_t055
Writes model_metrics_<tag>.csv (one row per report). Prints aggregates only.

Blinding: the Mistral seed-1 reports of the ORIGINAL runs (richness_label
'species', theta 0.55) are the blind human-annotation set; their per-report
rows are left out of the CSV unless --include-heldout is given. Aggregates
still include them (as model_stats.py always did).
"""
import argparse, csv, hashlib, json, re, sys
from collections import defaultdict

FREEZE = "verifier_freeze.txt"
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven "
                                     "twelve thirteen fourteen fifteen sixteen seventeen eighteen "
                                     "nineteen twenty".split())}
NUM = r"(\d+|" + "|".join(w for w in WORDS if w not in ("zero", "one")) + r")"


def check_freeze():
    for line in open(FREEZE, encoding="utf-8"):
        m = re.match(r"^([0-9a-f]{64})\s+(\S+)", line)
        if m and hashlib.sha256(open(m[2], "rb").read()).hexdigest() != m[1]:
            sys.exit(f"STOP: {m[2]} differs from {FREEZE}")


check_freeze()
from claim_parser import parse_report, split_sentences          # noqa: E402  (after the freeze check)
from claim_schema import verify_report, COMMON_NAMES             # noqa: E402
from reverify_saved import evidence_from_json                    # noqa: E402
from build_condition_table import categorize                     # noqa: E402

try:
    _TAX = json.load(open("fathomnet_reef/worms_taxonomy.json")).get("taxonomy", {})
except FileNotFoundError:
    _TAX = {}
GENERA = {n.split()[0] for n in list(_TAX) + list(COMMON_NAMES) if len(n.split()) == 2}
# binomials with an unknown genus: Latin-looking epithet, genus not an English sentence opener
LATIN_EPITHET = re.compile(r"(us|is|um|ae|ii|ensis|oides|atus|ata|inus|ina|ius|ianus|icus|ica|ulus|ula)$")
NOT_GENUS = set("""The This These Those That Their There Its In On At With From For Of An And But Or As
Overall Further Additionally Such Several Many Most Some Each All Both Other Another Our We However While
Although Notably Moreover Furthermore Given Despite Based During Among Survey Shannon Simpson Species Taxon
Taxa Dominant Coverage Evidence Detection Detections Low High Frames Unique Total Only Also Here Thus Hence
Since Because When Where Which What Whose Who Future Further Continued Additional Overall Finally
Similarly Likewise Meanwhile Nevertheless Nonetheless Consequently Therefore Importantly Interestingly
Lutjanidae Balistidae Haemulidae Pomacanthidae Sparidae Epinephelidae Serranidae Carangidae
Chaetodontidae Labridae Malacanthidae Priacanthidae""".split())
NOT_EPITHET = set("""genus status apparatus census consensus focus bonus campus virus surplus nexus
analysis basis axis emphasis thesis hypothesis synthesis diagnosis crisis this his is was thus plus
minimum maximum spectrum forum medium premium curriculum momentum album""".split())

# Words showing a guess is mentioned as rejected (not present): backed off, threshold, not confirmed ...
BACKOFF_CUE = re.compile(
    r"backed[- ]off|back(ed)?[- ]?off|backoff|threshold|not accepted|rejected|not (been |be )?confirmed|"
    r"unconfirmed|could not be|cannot be|can't be|unable to|insufficient|too low|fell short|"
    r"did not (meet|reach|pass|exceed)|originally (identified|classified|detected|labell?ed)|"
    r"initially (identified|classified|detected|labell?ed)|tentative|downgraded|instead of|"
    r"rather than", re.I)
# English names that pin down ONE species (generic ones such as "grouper" are not used)
_name_count = defaultdict(int)
for _names in COMMON_NAMES.values():
    for _n in _names:
        _name_count[_n] += 1
SPECIFIC_NAMES = {sp: {n for n in names if _name_count[n] == 1 and " " in n}
                  for sp, names in COMMON_NAMES.items()}


def to_int(tok):
    tok = tok.lower()
    return int(tok) if tok.isdigit() else WORDS.get(tok)


def name_patterns(sp):
    g, s = sp.split()
    pats = [re.escape(sp), rf"\b{g[0]}\.\s*{re.escape(s)}\b"]
    pats += [rf"\b{re.escape(n)}s?\b" for n in SPECIFIC_NAMES.get(sp, ())]
    return re.compile("|".join(pats), re.I)


# Every number the prompt shows or that follows directly from it, for the unmatched-number check.
def evidence_numbers(e):
    """(integers, decimals, fractions) the prompt shows or that follow directly from it."""
    sp = e["species"]
    ints = {0, e["diversity"]["richness"], e["coverage_frames_dropped"], len(sp)}
    total = sum(s["count_unique_tracks"] for s in sp)
    ints.add(total)
    decs = {round(e["diversity"]["shannon"], 2), 0.55}
    fracs = {e["diversity"]["dominance_frac"], e["coverage_low_conf_frac"]}
    ranks = defaultdict(int)
    for s in sp:
        ranks[s["rank"]] += 1
        ints |= {s["count_unique_tracks"], s["count_max_frame"], s["frames_present"]}
        decs |= {round(s["conf_mean"], 2)}
        fracs |= {s["conf_mean"], s["count_unique_tracks"] / max(total, 1)}
        for c in re.findall(r"conf_mean=([0-9.]+)", s.get("backoff_reason") or ""):
            decs.add(round(float(c), 2)); fracs.add(float(c))
        m = re.search(r"thr=([0-9.]+)", s.get("backoff_reason") or "")
        if m:
            decs.add(round(float(m[1]), 2)); fracs.add(float(m[1]))
    ints |= set(ranks.values())
    return ints, decs, fracs


def unmatched_numbers(text, e):
    ints, decs, fracs = evidence_numbers(e)
    out = []
    for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)(\s*(%|percent|per cent))?(?![\w])", text):
        v, pct = float(m[1]), bool(m[2])
        if pct:
            ok = any(abs(v - 100 * f) <= 1.0 for f in fracs)
        elif "." in m[1]:
            ok = any(abs(v - d) <= 0.0051 for d in decs) or any(abs(v - round(d, 1)) <= 0.051 for d in decs)
        else:
            ok = int(v) in ints
        if not ok:
            out.append(m[0].strip())
    for m in re.finditer(r"\b(" + "|".join(w for w in WORDS if w not in ("zero", "one")) + r")\b", text, re.I):
        if WORDS[m[1].lower()] not in ints:
            out.append(m[1])
    return out


def analyse_run(r):
    """r: one saved run (report + evidence). Returns a flat dict of measures."""
    e = r["evidence"]
    ev = evidence_from_json(e)
    claims = parse_report(r["report"], ev)
    res = verify_report(claims, ev)
    cats = defaultdict(int)
    hard = soft = 0
    for x in res:
        if not x.supported:
            cats[categorize(x.reason)] += 1
            hard += x.severity != "warn"
            soft += x.severity == "warn"

    text = r["report"]
    sents = split_sentences(text)
    entries = {s["taxon"] for s in e["species"]}
    guesses = [g for s in e["species"] if s["backed_off_from"]
               for g in [s["backed_off_from"]] + list(s.get("other_candidates") or [])]
    guess_present, guess_rejected = set(), set()
    for g in guesses:
        pat = name_patterns(g)
        for st in sents:
            if pat.search(st):
                (guess_rejected if BACKOFF_CUE.search(st) else guess_present).add(g)

    n_taxa = len(e["species"])
    n_species = sum(1 for s in e["species"] if s["rank"] == "species")
    n_family = n_taxa - n_species
    low = text.replace("\n", " ")
    rich = distinct = other = 0
    # Taxa counted as species is only possible when the record has family-level entries.
    if n_family:
        for m in re.finditer(r"species richness\s*(?:of|=|was|is|:|stands at|totals?|reached)?\s*(?:a total of\s*|approximately\s*|about\s*)?" + NUM + r"\b", low, re.I):
            rich += to_int(m[1]) == n_taxa
        for m in re.finditer(r"\b" + NUM + r"\s+(?:distinct|different|unique|individual|separate|identified|recorded|detected)?\s*species\b(?!-level| level)", low, re.I):
            distinct += to_int(m[1]) == n_taxa
        for m in re.finditer(r"\b" + NUM + r"\s+(?:other|additional|further|more)\s+species\b(?!-level| level)", low, re.I):
            other += to_int(m[1]) == n_taxa - 1

    known = entries | set(guesses)
    unrec = set()
    for m in re.finditer(r"\*?\b([A-Z][a-z]+) ([a-z]{3,})\b\*?", text):
        name = f"{m[1]} {m[2]}"
        if name in known or m[2] in ("spp", "sp"):
            continue
        italic = m[0].startswith("*") and m[0].endswith("*")
        latin = LATIN_EPITHET.search(m[2]) and m[2] not in NOT_EPITHET
        if italic or (latin and (m[1] in GENERA or (m[1] not in NOT_GENUS and len(m[1]) >= 4))):
            unrec.add(name)

    nums = unmatched_numbers(text, e)
    return {
        "model": r.get("model", "qwen3-8b"), "video": r["video"], "condition": r["condition"],
        "seed": r["seed"], "richness_label": r.get("richness_label", "species"),
        "theta": r.get("theta", 0.55),
        "n_sentences": len(sents), "n_claims": len(claims), "unsupported": hard + soft,
        "hard": hard, "soft": soft,
        "rate": round(100 * (hard + soft) / len(claims), 3) if claims else 0.0,
        "rank_violation": cats["rank_violation"], "numeric": sum(cats[c] for c in (
            "count_error", "frame_count_error", "stat_error", "confidence_error")),
        "wrong_family": cats["wrong_family"], "common_name": cats["common_name"],
        "missing_hedge": cats["missing_hedge"],
        "uncited_conclusions": cats["missing_citation"],
        "unrecorded_species_verifier": cats["unlisted_species"],
        "unrecorded_species_text": len(unrec),
        "n_taxa": n_taxa, "n_species_level": n_species, "n_family_level": n_family,
        "n_rejected_guesses": len(guesses),
        "rejected_named_present": len(guess_present),
        "rejected_mentioned_as_rejected": len(guess_rejected - guess_present),
        "taxa_as_species_richness_phrase": rich, "taxa_as_species_distinct_phrase": distinct,
        "taxa_as_species_other_phrase": other,
        "taxa_as_species_any": int(rich + distinct + other > 0),
        "unmatched_numbers": len(nums),
    }


def load_runs(path):
    runs = json.load(open(path))
    for r in runs:
        r.setdefault("model", "qwen3-8b")
    return [r for r in runs if r["condition"] != "template"]


def is_heldout(r):
    return (r.get("model") == "mistral-7b-v0.3" and r["seed"] == 1
            and r.get("richness_label", "species") == "species" and r.get("theta", 0.55) == 0.55)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--include-heldout", action="store_true",
                   help="also write per-report rows for the blind Mistral seed-1 set (after annotation)")
    a = p.parse_args()
    rows, masked = [], 0
    for path in a.inputs:
        for r in load_runs(path):
            m = analyse_run(r)
            m["source"] = path
            m["_heldout"] = is_heldout(r)
            rows.append(m)
    out = f"model_metrics_{a.tag}.csv"
    cols = [k for k in rows[0] if not k.startswith("_")]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for m in rows:
            if m["_heldout"] and not a.include_heldout:
                masked += 1
                continue
            w.writerow(m)
    print(f"{out}: {len(rows) - masked} rows" + (f" ({masked} blind Mistral seed-1 rows left out)" if masked else ""))
    agg = defaultdict(lambda: defaultdict(float))
    for m in rows:
        d = agg[m["model"]]
        for k in ("n_claims", "unsupported", "rejected_named_present", "n_rejected_guesses",
                  "taxa_as_species_richness_phrase", "taxa_as_species_distinct_phrase",
                  "taxa_as_species_other_phrase", "uncited_conclusions",
                  "unrecorded_species_verifier", "unrecorded_species_text", "unmatched_numbers"):
            d[k] += m[k]
        d["reports"] += 1
    print(f"{'model':16s} {'reports':>7s} {'unsupp%':>7s} {'guess-present':>13s} {'rich':>5s} {'dist':>5s} "
          f"{'other':>5s} {'uncited':>7s} {'unrec(v/t)':>10s} {'unmatched#':>10s}")
    for mdl, d in sorted(agg.items()):
        print(f"{mdl:16s} {int(d['reports']):7d} {100 * d['unsupported'] / max(d['n_claims'], 1):7.1f} "
              f"{int(d['rejected_named_present']):5d}/{int(d['n_rejected_guesses']):<7d} "
              f"{int(d['taxa_as_species_richness_phrase']):5d} {int(d['taxa_as_species_distinct_phrase']):5d} "
              f"{int(d['taxa_as_species_other_phrase']):5d} {int(d['uncited_conclusions']):7d} "
              f"{int(d['unrecorded_species_verifier']):4d}/{int(d['unrecorded_species_text']):<5d} "
              f"{int(d['unmatched_numbers']):10d}")


if __name__ == "__main__":
    main()
