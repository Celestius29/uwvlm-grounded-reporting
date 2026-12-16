"""
RELEASE HEADER
Purpose : Tables for the experiments: unsupported-claim rate old vs taxon label
          and by theta, taxa counted as species, rejected guesses named as
          present, other grounding measures.
Inputs  : backup/pipeline_results_{seeds,models}.json (original runs),
          results_taxonlabel_t050/t055/t060.json
Outputs : experiments_summary.md, summary_*.csv, model_metrics_<setting>.csv
Run     : python experiments_summary.py --theta-low 0.50 --theta-high 0.60
Paper   : Richness-label and backoff-threshold experiment tables.
------------------------------------------------------------------------
Scores the richness-label / threshold experiments with the frozen verifier
and grounding_analysis.py, and writes experiments_summary.md plus raw CSVs.
No generation, no detector.

Settings (a missing file is reported as "not run"):
  old_t055     original runs: backup/pipeline_results_seeds.json (Qwen) and
               backup/pipeline_results_models.json (Mistral, Llama);
               'Species richness' label, theta 0.55
  taxon_t055   results_taxonlabel_t055.json
  taxon_tLOW   results_taxonlabel_t<low>.json   (Experiment 2)
  taxon_tHIGH  results_taxonlabel_t<high>.json  (Experiment 2)

Rates: per model x condition, unsupported-claim rate per seed with the two
clips pooled (100 * unsupported / claims over both clips), then mean +- SD
over seeds (same definition as model_stats.py).

Outputs: experiments_summary.md, summary_rate_old_vs_taxon.csv,
summary_rate_theta.csv, summary_taxa_as_species.csv,
summary_rejected_guess.csv, summary_grounding_measures.csv,
model_metrics_<setting>.csv (per report; blind Mistral seed-1 rows of the
original runs left out).

Usage: python experiments_summary.py [--theta-low 0.50 --theta-high 0.60]
"""
import argparse, csv, json, os, statistics as st
from collections import defaultdict
from datetime import datetime

import grounding_analysis as ga        # checks the verifier freeze on import

MODELS = ["qwen3-8b", "mistral-7b-v0.3", "llama3.1-8b"]
CONDS = ["unconstrained", "structured", "verified", "full"]
EXPECTED = 120


def tname(t):
    return f"t{int(round(t * 100)):03d}"


def ms(xs):
    if not xs:
        return None, None, 0
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0), len(xs)


def fmt(m, s, n):
    return "not run" if m is None else f"{m:.1f} ± {s:.1f}" + ("" if n == 5 else f" (n={n})")


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--theta-low", type=float, default=0.50)
    p.add_argument("--theta-high", type=float, default=0.60)
    a = p.parse_args()

    settings = [("old_t055", ["backup/pipeline_results_seeds.json", "backup/pipeline_results_models.json"], 0.55),
                ("taxon_t055", ["results_taxonlabel_t055.json"], 0.55),
                (f"taxon_{tname(a.theta_low)}", [f"results_taxonlabel_{tname(a.theta_low)}.json"], a.theta_low),
                (f"taxon_{tname(a.theta_high)}", [f"results_taxonlabel_{tname(a.theta_high)}.json"], a.theta_high)]
    metrics, status = {}, {}
    for tag, files, theta in settings:
        if not all(os.path.exists(f) for f in files):
            status[tag] = "not run (file missing)"
            continue
        rows = []
        for f in files:
            for r in ga.load_runs(f):
                m = ga.analyse_run(r)
                m["_heldout"] = ga.is_heldout(r)
                rows.append(m)
        metrics[tag] = rows
        keys = {(m["model"], m["video"], m["condition"], m["seed"]) for m in rows}
        status[tag] = f"{len(rows)} reports" + ("" if len(keys) == EXPECTED == len(rows)
                                                 else f"  !! expected {EXPECTED} unique, got {len(keys)}")
        cols = [k for k in rows[0] if not k.startswith("_")]
        with open(f"model_metrics_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(m for m in rows if not m["_heldout"])
        print(f"{tag:14s} {status[tag]}")

    # Per (model, condition): one rate per seed, both clips pooled.
    def rates(tag):
        """(model, cond) -> list of per-seed pooled rates"""
        acc = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for m in metrics.get(tag, []):
            d = acc[(m["model"], m["condition"])][m["seed"]]
            d[0] += m["unsupported"]; d[1] += m["n_claims"]
        return {k: [100 * u / c for u, c in v.values() if c] for k, v in acc.items()}

    # ---- 1. old vs taxon label at 0.55
    r_old, r_new = rates("old_t055"), rates("taxon_t055")
    t1 = []
    for mdl in MODELS:
        for c in CONDS:
            o, n = ms(r_old.get((mdl, c), [])), ms(r_new.get((mdl, c), []))
            t1.append({"model": mdl, "condition": c,
                       "old_mean": o[0], "old_sd": o[1], "old_n_seeds": o[2],
                       "taxon_mean": n[0], "taxon_sd": n[1], "taxon_n_seeds": n[2],
                       "delta": (n[0] - o[0]) if None not in (n[0], o[0]) else None})
    write_csv("summary_rate_old_vs_taxon.csv", t1)

    # ---- 2. theta
    tags = [settings[2][0], "taxon_t055", settings[3][0]]
    rt = {t: rates(t) for t in tags}
    t2 = []
    for mdl in MODELS:
        for c in CONDS:
            row = {"model": mdl, "condition": c}
            for t in tags:
                m_, s_, n_ = ms(rt[t].get((mdl, c), []))
                row.update({f"{t}_mean": m_, f"{t}_sd": s_, f"{t}_n_seeds": n_})
            t2.append(row)
    write_csv("summary_rate_theta.csv", t2)

    # ---- 3. taxa counted as species
    t3 = []
    for mdl in MODELS:
        for c in CONDS:
            row = {"model": mdl, "condition": c}
            for tag in ("old_t055", "taxon_t055"):
                ms_ = [m for m in metrics.get(tag, []) if m["model"] == mdl and m["condition"] == c]
                for k in ("richness_phrase", "distinct_phrase", "other_phrase"):
                    row[f"{tag}_{k}"] = sum(m[f"taxa_as_species_{k}"] for m in ms_) if ms_ else None
                row[f"{tag}_reports_any"] = sum(m["taxa_as_species_any"] for m in ms_) if ms_ else None
                row[f"{tag}_reports"] = len(ms_)
            t3.append(row)
    write_csv("summary_taxa_as_species.csv", t3)

    # ---- 4. rejected guesses named as present, per theta
    t4 = []
    for tag, _, theta in settings:
        for mdl in MODELS + ["all"]:
            ms_ = [m for m in metrics.get(tag, []) if mdl in ("all", m["model"])]
            withg = [m for m in ms_ if m["n_rejected_guesses"]]
            t4.append({"setting": tag, "theta": theta, "model": mdl, "reports": len(ms_),
                       "reports_with_rejected_guesses": len(withg),
                       "reports_naming_one_as_present": sum(1 for m in withg if m["rejected_named_present"]),
                       "share_reports": (sum(1 for m in withg if m["rejected_named_present"]) / len(withg)) if withg else None,
                       "guesses_available": sum(m["n_rejected_guesses"] for m in ms_),
                       "guesses_named_present": sum(m["rejected_named_present"] for m in ms_),
                       "guesses_mentioned_as_rejected": sum(m["rejected_mentioned_as_rejected"] for m in ms_),
                       "verifier_rank_violations": sum(m["rank_violation"] for m in ms_)})
    write_csv("summary_rejected_guess.csv", t4)

    # ---- 5. other grounding measures (mean per report)
    t5 = []
    keys = ["uncited_conclusions", "unrecorded_species_verifier", "unrecorded_species_text",
            "unmatched_numbers", "rank_violation", "common_name", "missing_hedge"]
    for tag, _, _ in settings:
        for mdl in MODELS:
            for c in CONDS:
                ms_ = [m for m in metrics.get(tag, []) if m["model"] == mdl and m["condition"] == c]
                if ms_:
                    t5.append({"setting": tag, "model": mdl, "condition": c, "reports": len(ms_),
                               **{k: round(sum(m[k] for m in ms_) / len(ms_), 3) for k in keys}})
    write_csv("summary_grounding_measures.csv", t5)

    # ---- markdown
    L = [f"# Experiments: richness label and backoff threshold",
         f"Generated {datetime.now():%Y-%m-%d %H:%M} by experiments_summary.py. Verifier v2, frozen "
         "2026-12-03 (hashes checked). All reports re-scored with it against their stored evidence.", "",
         "## Inputs", md_table(["setting", "status"], [[t, status[t]] for t, _, _ in settings]), "",
         "Rates: unsupported claims / claims, both clips pooled per seed, mean ± SD over seeds "
         "(42, 1, 2, 3, 4). The 'old' runs include the Mistral seed-1 reports (blind annotation set) "
         "in the aggregates only.", "",
         "## 1. Unsupported-claim rate (%): old label vs taxon label (theta 0.55)",
         md_table(["model", "condition", "old ('Species richness')", "taxon label", "Δ"],
                  [[r["model"], r["condition"], fmt(r["old_mean"], r["old_sd"], r["old_n_seeds"]),
                    fmt(r["taxon_mean"], r["taxon_sd"], r["taxon_n_seeds"]),
                    "" if r["delta"] is None else f"{r['delta']:+.1f}"] for r in t1]), "",
         f"## 2. Unsupported-claim rate (%) by backoff threshold (taxon label)",
         md_table(["model", "condition"] + [f"theta {t[-3]}.{t[-2:]}" for t in tags],
                  [[r["model"], r["condition"]] + [fmt(r[f"{t}_mean"], r[f"{t}_sd"], r[f"{t}_n_seeds"])
                                                   for t in tags] for r in t2]), "",
         "## 3. Taxa counted as species (occurrences, summed over seeds and clips)",
         "richness = 'species richness of N'; distinct = 'N (distinct) species'; other = 'N other "
         "species' with N = taxa − 1; reports = reports with at least one.", "",
         md_table(["model", "condition", "old richness / distinct / other (reports)",
                   "taxon richness / distinct / other (reports)"],
                  [[r["model"], r["condition"]] + [
                      "not run" if r[f"{t}_reports_any"] is None else
                      f"{r[f'{t}_richness_phrase']} / {r[f'{t}_distinct_phrase']} / {r[f'{t}_other_phrase']} "
                      f"({r[f'{t}_reports_any']}/{r[f'{t}_reports']})" for t in ("old_t055", "taxon_t055")]
                   for r in t3]), "",
         "## 4. Rejected species guesses named as present",
         "Share = reports naming at least one rejected guess as present / reports whose evidence has "
         "at least one rejected guess.", "",
         md_table(["setting", "model", "share of reports", "guesses named present / available",
                   "mentioned as rejected", "verifier rank violations"],
                  [[r["setting"], r["model"],
                    "not run" if r["reports"] == 0 else ("n/a" if r["share_reports"] is None else
                     f"{100 * r['share_reports']:.1f}% ({r['reports_naming_one_as_present']}/{r['reports_with_rejected_guesses']})"),
                    f"{r['guesses_named_present']} / {r['guesses_available']}",
                    r["guesses_mentioned_as_rejected"], r["verifier_rank_violations"]] for r in t4]), "",
         "## 5. Other grounding measures", "Mean per report; full table in summary_grounding_measures.csv.", "",
         md_table(["setting", "model", "uncited", "unrecorded (verifier)", "unrecorded (text)",
                   "unmatched numbers"],
                  [[t, mdl] + [f"{st.mean(m[k] for m in metrics[t] if m['model'] == mdl):.2f}"
                               for k in ("uncited_conclusions", "unrecorded_species_verifier",
                                         "unrecorded_species_text", "unmatched_numbers")]
                   for t, _, _ in settings if t in metrics for mdl in MODELS
                   if any(m["model"] == mdl for m in metrics[t])]), "",
         "## Files", "summary_rate_old_vs_taxon.csv, summary_rate_theta.csv, summary_taxa_as_species.csv, "
         "summary_rejected_guess.csv, summary_grounding_measures.csv, model_metrics_<setting>.csv "
         "(per report; blind Mistral seed-1 rows of the original runs left out).", ""]
    open("experiments_summary.md", "w", encoding="utf-8").write("\n".join(L))
    ga.check_freeze()
    print("wrote experiments_summary.md and summary_*.csv")


if __name__ == "__main__":
    main()
